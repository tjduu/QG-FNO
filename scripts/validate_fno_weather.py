"""Validate FNO checkpoints, losses, and weather forecast artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from qg_closure.config import MODEL_DIR
from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.ml.fno import load_fno, real_parameter_count
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    COARSE_TIMESTEPS_PER_DAY,
    LEAD_N,
    N_SAMPLES,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.precision import NP_COMPLEX_DTYPE


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=("deterministic_fno", "stochastic_fno"),
        required=True,
    )
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args()

    is_deterministic = CLOSURE_VARIANTS[args.variant]["is_deterministic"]
    model_dir = Path(MODEL_DIR) / args.variant
    config_path = model_dir / "model_config.json"
    require(config_path.is_file(), f"Missing model configuration: {config_path}")
    metadata = json.loads(config_path.read_text())
    require(metadata.get("architecture") == "standard_fno2d", "Not a standard FNO")
    require(metadata.get("local_residual") == "pointwise_1x1", "Unexpected local branch")
    require(metadata.get("modes_x") == 16 and metadata.get("modes_y") == 16,
            "Expected 16 retained Fourier modes")

    expected_count = None
    for length in WINDOW_LENGTHS:
        path = model_dir / f"model_l{length}.eqx"
        require(path.is_file(), f"Missing checkpoint: {path}")
        model = load_fno(path, config_path)
        count = real_parameter_count(model)
        expected_count = count if expected_count is None else expected_count
        require(count == expected_count, f"Parameter count changed in {path}")
    require(500_000 <= expected_count <= 800_000,
            f"Unexpected FNO parameter count: {expected_count}")
    print(f"Loaded all FNO checkpoints; parameters={expected_count:,}")

    for name in (
        "batch_loss.npy",
        "epoch_loss.npy",
        "batch_test_loss.npy",
        "epoch_test_loss.npy",
    ):
        path = model_dir / name
        require(path.is_file(), f"Missing loss artifact: {path}")
        values = np.load(path)
        require(values.size > 0, f"Empty loss artifact: {path}")
        require(np.isfinite(values).all(), f"NaN/Inf in loss artifact: {path}")
        print(
            f"{name}: n={values.size}, first={float(values.flat[0]):.6g}, "
            f"last={float(values.flat[-1]):.6g}"
        )
    print("Checkpoint and loss validation: PASS")
    if args.checkpoints_only:
        return

    members = 1 if is_deterministic else N_SAMPLES
    expected_shape = (
        members,
        LEAD_N // COARSE_TIMESTEPS_PER_DAY + 1,
        2,
        COARSE_RESOLUTION,
        COARSE_RESOLUTION // 2 + 1,
    )
    expected_dtype = np.dtype(NP_COMPLEX_DTYPE)
    files_checked = 0
    minimum_spread = np.inf
    for length in WINDOW_LENGTHS:
        run_dir = model_dir / f"weather_runs_l{length}"
        for weather_index in range(N_WEATHERS):
            path = run_dir / f"qh_{weather_index}.npy"
            require(path.is_file(), f"Missing forecast: {path}")
            values = np.load(path, mmap_mode="r")
            require(values.shape == expected_shape,
                    f"Unexpected shape for {path}: {values.shape}; expected {expected_shape}")
            require(values.dtype == expected_dtype,
                    f"Unexpected dtype for {path}: {values.dtype}; expected {expected_dtype}")
            require(np.isfinite(values).all(), f"NaN/Inf in forecast: {path}")
            if not is_deterministic:
                spread = float(np.max(np.abs(values[1:, 1:] - values[:1, 1:])))
                require(spread > 0.0, f"Collapsed/identical ensemble in {path}")
                minimum_spread = min(minimum_spread, spread)
            files_checked += 1
        print(f"Window {length}: {N_WEATHERS} forecasts valid")

    spread_message = (
        "" if is_deterministic
        else f", minimum nonzero member difference={minimum_spread:.6g}"
    )
    print(f"Forecast validation: PASS ({files_checked} files{spread_message})")


if __name__ == "__main__":
    main()
