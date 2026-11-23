"""Fail-fast checks for deterministic and stochastic FNO weather runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import equinox
import jax
import jax.numpy as jnp
import numpy as np
import optax

from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.ml.fno import FNO2d, apply_fno, real_parameter_count
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    LEAD_N,
    N_SAMPLES,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.precision import ENABLE_X64, MIXED_PRECISION, REAL_DTYPE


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
    parser.add_argument(
        "--variant",
        choices=(
            "deterministic_fno",
            "deterministic_fno_local",
            "deterministic_fno_m28w7",
            "deterministic_fno_m32w12",
            "deterministic_fno_m16w24",
            "deterministic_fno_m16w24_fp32",
            "stochastic_fno",
            "stochastic_fno_m16w24",
            "stochastic_fno_m16w24_fp32",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = CLOSURE_VARIANTS[args.variant]
    is_deterministic = config["is_deterministic"]
    expected_loss = config["loss_fn"]
    expected_mixed_precision = config.get("fno_mixed_precision", True)
    if os.environ.get("QG_MODEL_VARIANT") != args.variant:
        raise RuntimeError(f"QG_MODEL_VARIANT must be {args.variant}")
    if os.environ.get("QG_LOSS_FN") != expected_loss:
        raise RuntimeError(f"{args.variant} requires QG_LOSS_FN={expected_loss}")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Expected JAX GPU backend, got {jax.default_backend()}")
    requested_devices = int(os.environ.get("QG_NUM_GPUS", "1"))
    if requested_devices < 1:
        raise RuntimeError("QG_NUM_GPUS must be positive")
    if jax.local_device_count() != requested_devices:
        raise RuntimeError(
            f"Requested {requested_devices} JAX devices but found "
            f"{jax.local_device_count()}: {jax.local_devices()}"
        )
    expected_windows = [1, 12, 24, 48, 96, 144, 216, 288, 360]
    if WINDOW_LENGTHS.tolist() != expected_windows:
        raise RuntimeError(f"Unexpected training windows: {WINDOW_LENGTHS}")
    if LEAD_N != 360 or N_WEATHERS != 50:
        raise RuntimeError(
            f"Expected lead=360 and 50 weathers, got {LEAD_N} and {N_WEATHERS}"
        )
    training_members = 1 if is_deterministic else int(
        os.environ.get("QG_TRAIN_SAMPLES", "4")
    )
    if not is_deterministic and (training_members != 4 or N_SAMPLES != 20):
        raise RuntimeError(
            "Stochastic FNO requires 4 training and 20 evaluation members"
        )
    if ENABLE_X64 or MIXED_PRECISION != expected_mixed_precision:
        raise RuntimeError(
            "Expected FP32/complex64 QG and spectral arithmetic with "
            f"pointwise mixed_bfloat16={expected_mixed_precision}; got "
            f"x64={ENABLE_X64}, mixed_bfloat16={MIXED_PRECISION}"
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
                f"Unexpected dtype {metadata['dtype']} in {metadata['path']}"
            )
    required_validation = N_WEATHERS * LEAD_N + 1
    if validation["shape"][0] < required_validation:
        raise RuntimeError(
            f"Validation data has {validation['shape'][0]} snapshots; "
            f"at least {required_validation} are required"
        )

    input_channels = 2 if is_deterministic else 4
    model = FNO2d(
        input_channels,
        width=config.get("fno_width", 12),
        modes_x=config.get("fno_modes_x", 16),
        modes_y=config.get("fno_modes_y", 16),
        n_blocks=config.get("fno_n_blocks", 4),
        projection_width=config.get("fno_projection_width", 32),
        local_kernel_size=config.get("fno_local_kernel_size", 0),
        mixed_precision=expected_mixed_precision,
        key=jax.random.PRNGKey(1),
    )
    parameter_count = real_parameter_count(model)
    if not 500_000 <= parameter_count <= 3_000_000:
        raise RuntimeError(f"Unexpected FNO parameter count: {parameter_count}")
    sample = jnp.zeros(
        (1, input_channels, COARSE_RESOLUTION, COARSE_RESOLUTION),
        dtype=REAL_DTYPE,
    )
    output = jax.jit(apply_fno)(model, sample)
    output.block_until_ready()
    if output.shape != (1, 2, COARSE_RESOLUTION, COARSE_RESOLUTION):
        raise RuntimeError(f"Unexpected FNO output shape: {output.shape}")
    if output.dtype != REAL_DTYPE or not bool(jnp.isfinite(output).all()):
        raise RuntimeError(f"Invalid FNO output dtype/values: {output.dtype}")

    configuration = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "jax_version": jax.__version__,
        "equinox_version": equinox.__version__,
        "optax_version": optax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "data_parallel_devices": requested_devices,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data_dir": str(DATA_DIR),
        "model_dir": str(MODEL_DIR),
        "variant": args.variant,
        "training_data": training,
        "validation_data": validation,
        "window_lengths": expected_windows,
        "weather_lead_steps": LEAD_N,
        "n_weathers": N_WEATHERS,
        "training_ensemble_members": training_members,
        "weather_ensemble_members": 1 if is_deterministic else N_SAMPLES,
        "loss": expected_loss,
        "parameter_count": parameter_count,
        "model": model.config(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(configuration, indent=2) + "\n")

    print(
        f"JAX {jax.__version__}, Equinox {equinox.__version__}, "
        f"Optax {optax.__version__}"
    )
    print(f"Backend: {jax.default_backend()}, devices: {jax.devices()}")
    print(f"FNO parameters: {parameter_count:,}; output: {output.shape} {output.dtype}")
    print(f"Configuration saved to {args.output}")
    print("FNO preflight: PASS")


if __name__ == "__main__":
    main()
