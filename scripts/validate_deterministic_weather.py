"""Validate deterministic training and 30-day weather artifacts."""

import argparse
from pathlib import Path

import numpy as np

from qg_closure.config import MODEL_DIR
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    COARSE_TIMESTEPS_PER_DAY,
    LEAD_N,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.precision import NP_COMPLEX_DTYPE


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args()

    model_dir = Path(MODEL_DIR) / "deterministic"
    for length in WINDOW_LENGTHS:
        path = model_dir / f"nn_1_l{length}.keras"
        require(path.is_file(), f"Missing checkpoint: {path}")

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

    expected_shape = (
        1,
        LEAD_N // COARSE_TIMESTEPS_PER_DAY + 1,
        2,
        COARSE_RESOLUTION,
        COARSE_RESOLUTION // 2 + 1,
    )
    expected_dtype = np.dtype(NP_COMPLEX_DTYPE)
    files_checked = 0
    for length in WINDOW_LENGTHS:
        run_dir = model_dir / f"weather_runs_l{length}"
        for weather_index in range(N_WEATHERS):
            path = run_dir / f"qh_{weather_index}.npy"
            require(path.is_file(), f"Missing forecast: {path}")
            values = np.load(path, mmap_mode="r")
            require(
                values.shape == expected_shape,
                f"Unexpected shape for {path}: {values.shape}; "
                f"expected {expected_shape}",
            )
            require(
                values.dtype == expected_dtype,
                f"Unexpected dtype for {path}: {values.dtype}; "
                f"expected {expected_dtype}",
            )
            require(np.isfinite(values).all(), f"NaN/Inf in forecast: {path}")
            files_checked += 1
        print(f"Window {length}: {N_WEATHERS} forecasts valid")

    print(f"Forecast validation: PASS ({files_checked} files)")


if __name__ == "__main__":
    main()
