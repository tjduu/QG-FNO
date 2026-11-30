"""Validate artifacts produced by workflows/run_quick_test.sh."""

import os
from pathlib import Path

import numpy as np

from qg_closure.config import MODEL_DIR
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
    requested_models = [
        item.strip() for item in os.environ.get(
            "QG_MODELS", "no_closure,stochastic"
        ).split(",") if item.strip()
    ]

    stochastic_dir = Path(MODEL_DIR) / "stochastic"
    for length in WINDOW_LENGTHS:
        require(
            (stochastic_dir / f"nn_1_l{length}.keras").exists(),
            f"Missing stochastic checkpoint for window {length}",
        )

    for loss_name in ("batch_loss.npy", "batch_test_loss.npy"):
        values = np.load(stochastic_dir / loss_name)
        require(values.size > 0, f"{loss_name} is empty")
        require(np.isfinite(values).all(), f"{loss_name} contains NaN/Inf")

    expected_times = LEAD_N // COARSE_TIMESTEPS_PER_DAY + 1
    for model_name in requested_models:
        expected_members = 1 if model_name != "stochastic" else N_SAMPLES
        for length in WINDOW_LENGTHS:
            run_dir = Path(MODEL_DIR) / model_name / f"weather_runs_l{length}"
            for weather_index in range(N_WEATHERS):
                path = run_dir / f"qh_{weather_index}.npy"
                require(path.exists(), f"Missing weather artifact: {path}")
                values = np.load(path)
                expected_shape = (
                    expected_members,
                    expected_times,
                    2,
                    COARSE_RESOLUTION,
                    COARSE_RESOLUTION // 2 + 1,
                )
                require(
                    values.shape == expected_shape,
                    f"Unexpected shape for {path}: {values.shape}, "
                    f"expected {expected_shape}",
                )
                require(np.isfinite(values).all(), f"{path} contains NaN/Inf")
                require(
                    values.dtype == np.dtype(NP_COMPLEX_DTYPE),
                    f"Unexpected dtype for {path}: {values.dtype}",
                )

    print(f"Validated quick-test artifacts under {MODEL_DIR}")
    print("Real-data training and weather smoke test: PASS")


if __name__ == "__main__":
    main()
