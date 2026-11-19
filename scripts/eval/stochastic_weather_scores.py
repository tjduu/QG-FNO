"""Compute daily fair energy scores for stochastic weather ensembles."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.core.model import Model
from qg_closure.pipeline_config import (
    COARSE_RESOLUTION,
    COARSE_TIMESTEPS_PER_DAY,
    LEAD_N,
    N_SAMPLES,
    N_WEATHERS,
    WINDOW_LENGTHS,
)
from qg_closure.utils import coarsen_model


def fair_energy_score(truth, ensemble):
    """Fair finite-ensemble energy score at each lead time.

    This is algebraically equivalent to ``scores_np.energy`` but evaluates
    member distances through small Gram matrices, avoiding an approximately
    800 MiB broadcast for a 20-member, 31-time, 64-square forecast.
    """
    truth_flat = truth.reshape((truth.shape[0], -1))
    ensemble_flat = ensemble.reshape(ensemble.shape[:2] + (-1,))
    n_members = ensemble_flat.shape[0]
    if n_members < 2:
        raise ValueError("The fair energy score requires at least two members")

    accuracy = np.linalg.norm(
        ensemble_flat - truth_flat[None], axis=-1
    ).mean(axis=0)
    squared_norms = np.sum(ensemble_flat * ensemble_flat, axis=-1).T
    gram = np.einsum(
        "std,rtd->tsr", ensemble_flat, ensemble_flat, optimize=True
    )
    squared_distances = (
        squared_norms[:, :, None]
        + squared_norms[:, None, :]
        - 2.0 * gram
    )
    member_index = np.arange(n_members)
    squared_distances[:, member_index, member_index] = 0.0
    pairwise_distance = np.sqrt(
        np.maximum(squared_distances, 0.0)
    ).mean(axis=(1, 2))
    return accuracy - 0.5 * pairwise_distance * n_members / (n_members - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = Path(DATA_DIR) / "nx1024"
    model_name = os.environ.get("QG_MODEL_NAME", "stochastic")
    model_dir = Path(MODEL_DIR) / model_name

    model = Model.load(str(data_root / "m.pkl"))
    coarse = coarsen_model(model, factor=model.grid.n_x // COARSE_RESOLUTION)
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
    truth = np.fft.irfft2(truth * spectral_filter)

    rows = []
    for length in WINDOW_LENGTHS:
        scores = []
        run_dir = model_dir / f"weather_runs_l{length}"
        invalid_files = []
        for weather_index in range(N_WEATHERS):
            forecast_h = np.load(run_dir / f"qh_{weather_index}.npy")
            if forecast_h.shape[0] != N_SAMPLES:
                raise RuntimeError(
                    f"Expected {N_SAMPLES} members in weather {weather_index}, "
                    f"window {length}; got {forecast_h.shape[0]}"
                )
            if not np.isfinite(forecast_h).all():
                invalid_files.append(f"qh_{weather_index}.npy")
                continue
            forecast = np.fft.irfft2(forecast_h)
            scores.append(fair_energy_score(truth[weather_index], forecast))
        if invalid_files:
            print(
                f"Window {length}: SKIPPED because {len(invalid_files)}/"
                f"{N_WEATHERS} forecasts contain NaN/Inf"
            )
            continue
        scores = np.stack(scores)

        for day in range(scores.shape[1]):
            values = scores[:, day]
            rows.append(
                {
                    "window_steps": int(length),
                    "window_days": float(length / COARSE_TIMESTEPS_PER_DAY),
                    "lead_day": day,
                    "mean_energy_score": float(values.mean()),
                    "median_energy_score": float(np.median(values)),
                    "std_energy_score": float(values.std()),
                    "min_energy_score": float(values.min()),
                    "max_energy_score": float(values.max()),
                    "n_weathers": N_WEATHERS,
                    "ensemble_members": N_SAMPLES,
                }
            )
        print(
            f"Window {length}: day-30 mean energy score="
            f"{scores[:, -1].mean():.6g}"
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
