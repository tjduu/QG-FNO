"""Compute daily physical-space L2 errors for deterministic weather runs."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from qg_closure.analysis.scores_np import l2
from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.core.model import Model
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    COARSE_TIMESTEPS_PER_DAY,
    LEAD_N,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.utils import coarsen_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = Path(DATA_DIR) / "nx1024"
    model_name = os.environ.get("QG_MODEL_NAME", "deterministic")
    model_dir = Path(MODEL_DIR) / model_name

    model = Model.load(str(data_root / "m.pkl"))
    coarse = coarsen_model(
        model, factor=model.grid.n_x // COARSE_RESOLUTION
    )
    spectral_filter = np.asarray(
        coarse.mechanisms["spectral_filter"].exp_filter
    )

    validation = np.load(data_root / "validation_data.npy", mmap_mode="r")
    daily_offsets = np.arange(
        0, LEAD_N + 1, COARSE_TIMESTEPS_PER_DAY, dtype=int
    )
    truth = np.stack(
        [
            np.asarray(validation[i * LEAD_N + daily_offsets])
            for i in range(N_WEATHERS)
        ]
    )
    truth = truth * spectral_filter
    truth = np.fft.irfft2(truth)

    rows = []
    for length in WINDOW_LENGTHS:
        errors = []
        run_dir = model_dir / f"weather_runs_l{length}"
        invalid_files = []
        for weather_index in range(N_WEATHERS):
            forecast_h = np.load(run_dir / f"qh_{weather_index}.npy")[0]
            if not np.isfinite(forecast_h).all():
                invalid_files.append(f"qh_{weather_index}.npy")
                continue
            forecast = np.fft.irfft2(forecast_h)
            errors.append(l2(truth[weather_index], forecast))
        if invalid_files:
            print(
                f"Window {length}: SKIPPED because {len(invalid_files)}/"
                f"{N_WEATHERS} forecasts contain NaN/Inf"
            )
            continue
        errors = np.stack(errors)

        for day in range(errors.shape[1]):
            values = errors[:, day]
            rows.append(
                {
                    "window_steps": int(length),
                    "window_days": float(length / COARSE_TIMESTEPS_PER_DAY),
                    "lead_day": day,
                    "mean_l2": float(values.mean()),
                    "median_l2": float(np.median(values)),
                    "std_l2": float(values.std()),
                    "min_l2": float(values.min()),
                    "max_l2": float(values.max()),
                    "n_weathers": N_WEATHERS,
                }
            )
        print(
            f"Window {length}: day-30 mean L2={errors[:, -1].mean():.6g}"
        )

    if not rows:
        raise RuntimeError("No fully finite checkpoint was available for scoring")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} daily score rows to {args.output}")


if __name__ == "__main__":
    main()
