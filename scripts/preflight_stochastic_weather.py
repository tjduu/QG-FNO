"""Fail-fast checks for the optimized stochastic QG weather experiment."""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import jax
import keras
import numpy as np

from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    LEAD_N,
    N_SAMPLES,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.precision import ENABLE_X64, MIXED_PRECISION


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def array_metadata(path):
    array = np.load(path, mmap_mode="r")
    return {
        "path": str(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "size_bytes": path.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected JAX GPU backend, got {jax.default_backend()}")

    expected_windows = [1, 12, 24, 48, 96, 144, 216, 288, 360]
    if WINDOW_LENGTHS.tolist() != expected_windows:
        raise RuntimeError(f"Unexpected training windows: {WINDOW_LENGTHS}")
    if LEAD_N != 360 or N_WEATHERS != 50 or N_SAMPLES != 20:
        raise RuntimeError(
            "Expected 360-step lead, 50 weather cases, and 20 evaluation "
            f"members; got {LEAD_N}, {N_WEATHERS}, and {N_SAMPLES}"
        )
    training_members = int(os.environ.get("QG_TRAIN_SAMPLES", "4"))
    if training_members != 4:
        raise RuntimeError(
            f"Paper-aligned stochastic training requires 4 members, got {training_members}"
        )
    if os.environ.get("QG_LOSS_FN") != "energy":
        raise RuntimeError("Stochastic training must use QG_LOSS_FN=energy")
    if ENABLE_X64 or not MIXED_PRECISION:
        raise RuntimeError(
            "Expected optimized FP32 QG plus mixed-bfloat16 neural precision"
        )

    data_root = Path(DATA_DIR) / "nx1024"
    required = [
        data_root / "m.pkl",
        data_root / "training_data.npy",
        data_root / "validation_data.npy",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input files: {missing}")

    training = array_metadata(required[1])
    validation = array_metadata(required[2])
    expected_tail = [2, COARSE_RESOLUTION, COARSE_RESOLUTION // 2 + 1]
    for metadata in (training, validation):
        if metadata["shape"][1:] != expected_tail:
            raise RuntimeError(
                f"Unexpected data shape {metadata['shape']} in {metadata['path']}"
            )
        if metadata["dtype"] not in {"complex64", "complex128"}:
            raise RuntimeError(
                f"Unexpected data dtype {metadata['dtype']} in {metadata['path']}"
            )
    required_validation = N_WEATHERS * LEAD_N + 1
    if validation["shape"][0] < required_validation:
        raise RuntimeError(
            f"Validation data has {validation['shape'][0]} snapshots; "
            f"at least {required_validation} are required"
        )

    configuration = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "jax_version": jax.__version__,
        "keras_version": keras.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_dir": str(DATA_DIR),
        "model_dir": str(MODEL_DIR),
        "training_data": training,
        "validation_data": validation,
        "window_lengths": expected_windows,
        "weather_lead_steps": LEAD_N,
        "weather_lead_days": 30,
        "n_weathers": N_WEATHERS,
        "training_ensemble_members": training_members,
        "weather_ensemble_members": N_SAMPLES,
        "qg_resolution": COARSE_RESOLUTION,
        "qg_x64": ENABLE_X64,
        "neural_mixed_bfloat16": MIXED_PRECISION,
        "loss": "energy_score",
        "mode": "stochastic",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(configuration, indent=2) + "\n")

    print(f"JAX {jax.__version__}, Keras {keras.__version__}")
    print(f"Backend: {jax.default_backend()}, devices: {jax.devices()}")
    print(f"Training data: {training['shape']} {training['dtype']}")
    print(f"Validation data: {validation['shape']} {validation['dtype']}")
    print("Training ensemble: 4; weather ensemble: 20")
    print(f"Configuration saved to {args.output}")
    print("Preflight: PASS")


if __name__ == "__main__":
    main()
