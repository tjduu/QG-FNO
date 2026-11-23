"""Validate FNO checkpoints, losses, and weather forecast artifacts."""

from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--checkpoints-only", action="store_true")
    parser.add_argument("--stability-report", type=Path)
    args = parser.parse_args()

    is_deterministic = CLOSURE_VARIANTS[args.variant]["is_deterministic"]
    model_dir = Path(MODEL_DIR) / args.variant
    config_path = model_dir / "model_config.json"
    require(config_path.is_file(), f"Missing model configuration: {config_path}")
    metadata = json.loads(config_path.read_text())
    variant_config = CLOSURE_VARIANTS[args.variant]
    expected_kernel = variant_config.get("fno_local_kernel_size", 0)
    expected_width = variant_config.get("fno_width", 12)
    expected_modes_x = variant_config.get("fno_modes_x", 16)
    expected_modes_y = variant_config.get("fno_modes_y", 16)
    expected_blocks = variant_config.get("fno_n_blocks", 4)
    expected_projection = variant_config.get("fno_projection_width", 32)
    expected_mixed_precision = variant_config.get("fno_mixed_precision", True)
    expected_architecture = (
        "fno2d_local3x3" if expected_kernel == 3 else "standard_fno2d"
    )
    require(
        metadata.get("architecture") == expected_architecture,
        "Unexpected FNO architecture",
    )
    expected_residual = (
        "pointwise_1x1+periodic_3x3"
        if expected_kernel == 3 else "pointwise_1x1"
    )
    require(
        metadata.get("local_kernel_size", 0) == expected_kernel,
        "Unexpected local kernel size",
    )
    require(
        metadata.get("local_residual") == expected_residual,
        "Unexpected local branch",
    )
    require(metadata.get("width") == expected_width,
            f"Expected FNO width {expected_width}")
    require(
        metadata.get("modes_x") == expected_modes_x
        and metadata.get("modes_y") == expected_modes_y,
        f"Expected retained Fourier modes {expected_modes_y}x{expected_modes_x}",
    )
    require(metadata.get("n_blocks") == expected_blocks,
            f"Expected {expected_blocks} FNO blocks")
    require(metadata.get("projection_width") == expected_projection,
            f"Expected projection width {expected_projection}")
    require(
        metadata.get("mixed_precision_pointwise") == expected_mixed_precision,
        f"Expected pointwise mixed precision {expected_mixed_precision}",
    )
    require(metadata.get("real_dtype", "float32") == "float32",
            "Expected FP32 FNO variables")
    require(
        metadata.get("complex_dtype", metadata.get("spectral_precision"))
        == "complex64",
        "Expected complex64 FNO spectral arithmetic",
    )

    expected_count = None
    for length in WINDOW_LENGTHS:
        path = model_dir / f"model_l{length}.eqx"
        require(path.is_file(), f"Missing checkpoint: {path}")
        model = load_fno(path, config_path)
        count = real_parameter_count(model)
        expected_count = count if expected_count is None else expected_count
        require(count == expected_count, f"Parameter count changed in {path}")
    require(500_000 <= expected_count <= 3_000_000,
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
    stability_rows = []
    for length in WINDOW_LENGTHS:
        run_dir = model_dir / f"weather_runs_l{length}"
        failed_files = []
        for weather_index in range(N_WEATHERS):
            path = run_dir / f"qh_{weather_index}.npy"
            require(path.is_file(), f"Missing forecast: {path}")
            values = np.load(path, mmap_mode="r")
            require(values.shape == expected_shape,
                    f"Unexpected shape for {path}: {values.shape}; expected {expected_shape}")
            require(values.dtype == expected_dtype,
                    f"Unexpected dtype for {path}: {values.dtype}; expected {expected_dtype}")
            if not np.isfinite(values).all():
                failed_files.append(path.name)
                files_checked += 1
                continue
            if not is_deterministic:
                spread = float(np.max(np.abs(values[1:, 1:] - values[:1, 1:])))
                require(spread > 0.0, f"Collapsed/identical ensemble in {path}")
                minimum_spread = min(minimum_spread, spread)
            files_checked += 1
        finite_count = N_WEATHERS - len(failed_files)
        stability_rows.append({
            "window_steps": int(length),
            "window_days": float(length / COARSE_TIMESTEPS_PER_DAY),
            "finite_forecasts": finite_count,
            "failed_forecasts": len(failed_files),
            "total_forecasts": N_WEATHERS,
            "status": "stable" if not failed_files else "unstable",
            "failed_files": ";".join(failed_files),
        })
        print(
            f"Window {length}: {finite_count}/{N_WEATHERS} forecasts finite"
        )

    if args.stability_report is not None:
        args.stability_report.parent.mkdir(parents=True, exist_ok=True)
        with args.stability_report.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(stability_rows[0]))
            writer.writeheader()
            writer.writerows(stability_rows)
        print(f"Stability report: {args.stability_report}")

    final_status = stability_rows[-1]
    require(
        final_status["failed_forecasts"] == 0,
        "Final FNO checkpoint is unstable: "
        f"{final_status['failed_forecasts']}/{N_WEATHERS} forecasts failed",
    )
    unstable_early = [
        row for row in stability_rows[:-1] if row["failed_forecasts"]
    ]
    if unstable_early:
        print(
            "Warning: unstable early checkpoints will be excluded from "
            "numerical scoring."
        )

    spread_message = (
        "" if is_deterministic
        else f", minimum nonzero member difference={minimum_spread:.6g}"
    )
    print(
        "Forecast validation: PASS for final checkpoint "
        f"({files_checked} files checked{spread_message})"
    )


if __name__ == "__main__":
    main()
