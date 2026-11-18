"""Focused deterministic/stochastic weather evaluation.

This evaluation keeps two ideas from the Ross benchmark that transfer cleanly
to this repository: online trajectory verification and scale-aware physical
assessment.  It intentionally does not claim ensemble calibration because the
dataset contains only one verifying truth trajectory per coarse initial state.

The first contiguous group of forecast cases selects one training horizon per
model.  The remaining cases are then used for locked reporting.  The primary
metric is a dimensionless fair energy score, balanced across low, middle, and
high Fourier bands over lead days 10--30.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qg_closure.analysis.weather_evaluation import (
    BAND_NAMES,
    bootstrap_mean_interval,
    circular_block_bootstrap_indices,
    layer_rms,
    normalized_energy_components,
    radial_scale_masks,
)


MODEL_COLOURS = {"deterministic": "#2868B2", "stochastic": "#D1495B"}
BAND_LABELS = {
    "full": "Full field",
    "low": "Large scales",
    "middle": "Intermediate scales",
    "high": "Near-cutoff scales",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the focused multiscale weather evaluation."
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="Data root containing nx1024/m.pkl and validation_data.npy.",
    )
    parser.add_argument(
        "--deterministic-workspace", type=Path, required=True,
        help="Workspace containing the requested deterministic model.",
    )
    parser.add_argument(
        "--stochastic-workspace", type=Path, required=True,
        help="Workspace containing the requested stochastic model.",
    )
    parser.add_argument(
        "--deterministic-model-name", default="deterministic",
        help="Model directory within the deterministic workspace.",
    )
    parser.add_argument(
        "--stochastic-model-name", default="stochastic",
        help="Model directory within the stochastic workspace.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selection-cases", type=int, default=25,
        help="First contiguous cases used only to select a horizon (default: 25).",
    )
    parser.add_argument(
        "--selection-start-day", type=int, default=10,
        help="First lead day in the fixed horizon-selection objective.",
    )
    parser.add_argument(
        "--coarse-steps-per-day", type=int, default=12,
        help="Coarse QG steps between daily outputs (default: 12).",
    )
    parser.add_argument(
        "--bootstrap-samples", type=int, default=1000,
        help="Moving-block bootstrap replicates (default: 1000).",
    )
    parser.add_argument(
        "--bootstrap-block-size", type=int, default=2,
        help="Adjacent forecast cases per bootstrap block (default: 2).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def resolve_model_dir(workspace: Path, model: str) -> Path:
    candidates = (
        workspace / "models" / model,
        workspace / model,
        workspace,
    )
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("weather_runs_l*")):
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find weather_runs_l* for {model} under {workspace}"
    )


def available_windows(model_dir: Path) -> list[int]:
    windows = []
    for path in model_dir.glob("weather_runs_l*"):
        match = re.fullmatch(r"weather_runs_l(\d+)", path.name)
        if match:
            windows.append(int(match.group(1)))
    return sorted(set(windows))


def contiguous_case_count(run_dir: Path) -> int:
    indices = []
    for path in run_dir.glob("qh_*.npy"):
        match = re.fullmatch(r"qh_(\d+)\.npy", path.name)
        if match:
            indices.append(int(match.group(1)))
    indices = sorted(indices)
    if not indices or indices != list(range(len(indices))):
        raise RuntimeError(f"Forecast case files are not contiguous in {run_dir}")
    return len(indices)


def inspect_forecasts(model_dirs: dict[str, Path]):
    windows_by_model = {
        model: available_windows(path) for model, path in model_dirs.items()
    }
    if not all(windows_by_model.values()):
        raise RuntimeError(f"Missing weather windows: {windows_by_model}")
    if windows_by_model["deterministic"] != windows_by_model["stochastic"]:
        raise RuntimeError(
            "Deterministic and stochastic windows do not match: "
            f"{windows_by_model}"
        )
    windows = windows_by_model["deterministic"]

    metadata = {}
    counts = []
    for model, model_dir in model_dirs.items():
        for window in windows:
            run_dir = model_dir / f"weather_runs_l{window}"
            counts.append(contiguous_case_count(run_dir))
        sample = np.load(
            model_dir / f"weather_runs_l{windows[0]}" / "qh_0.npy",
            mmap_mode="r",
        )
        if sample.ndim != 5:
            raise RuntimeError(
                f"Expected member,time,layer,y,xh in {model}; got {sample.shape}"
            )
        metadata[model] = {
            "members": int(sample.shape[0]),
            "times": int(sample.shape[1]),
            "layers": int(sample.shape[2]),
            "n_y": int(sample.shape[3]),
            "n_x_rfft": int(sample.shape[4]),
            "dtype": str(sample.dtype),
        }
    if len(set(counts)) != 1:
        raise RuntimeError("Weather windows contain different numbers of cases")
    if metadata["deterministic"]["members"] != 1:
        raise RuntimeError("Deterministic forecasts must contain exactly one member")
    if metadata["stochastic"]["members"] < 2:
        raise RuntimeError("Stochastic forecasts require at least two members")
    shape_keys = ("times", "layers", "n_y", "n_x_rfft")
    if any(
        metadata["deterministic"][key] != metadata["stochastic"][key]
        for key in shape_keys
    ):
        raise RuntimeError(f"Forecast shapes do not match: {metadata}")
    return windows, counts[0], metadata


def load_reference(
    data_dir: Path,
    n_cases: int,
    n_times: int,
    coarse_steps_per_day: int,
    coarse_resolution: int,
):
    # Imports are intentionally local so --help and metric unit tests do not
    # initialize JAX.
    from qg_closure.core.model import Model
    from qg_closure.utils import coarsen_model

    data_root = data_dir / "nx1024"
    model_path = data_root / "m.pkl"
    validation_path = data_root / "validation_data.npy"
    if not model_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(
            f"Expected {model_path} and {validation_path}"
        )

    model = Model.load(str(model_path))
    coarse = coarsen_model(
        model, factor=model.grid.n_x // coarse_resolution
    )
    spectral_filter = np.asarray(
        coarse.mechanisms["spectral_filter"].exp_filter
    )

    forecast_steps = (n_times - 1) * coarse_steps_per_day
    daily_offsets = np.arange(n_times) * coarse_steps_per_day
    validation = np.load(validation_path, mmap_mode="r")
    required = n_cases * forecast_steps + 1
    if validation.shape[0] < required:
        raise RuntimeError(
            f"Validation data has {validation.shape[0]} snapshots; "
            f"at least {required} are required"
        )
    reference_h = np.stack(
        [
            np.asarray(validation[case * forecast_steps + daily_offsets])
            for case in range(n_cases)
        ]
    )
    return reference_h * spectral_filter, forecast_steps, validation_path


def build_truth_bands(reference_h, masks, selection_cases):
    truth_bands = {}
    normalizations = {}
    for band in BAND_NAMES:
        truth = np.fft.irfft2(reference_h * masks[band])
        truth_bands[band] = truth
        normalizations[band] = layer_rms(truth[:selection_cases])
    return truth_bands, normalizations


def score_all_forecasts(
    model_dirs,
    windows,
    n_cases,
    selection_cases,
    masks,
    truth_bands,
    normalizations,
    coarse_steps_per_day,
):
    rows = []
    total = len(model_dirs) * len(windows) * n_cases
    completed = 0
    for model, model_dir in model_dirs.items():
        for window in windows:
            run_dir = model_dir / f"weather_runs_l{window}"
            for case in range(n_cases):
                forecast_h = np.load(run_dir / f"qh_{case}.npy")
                for band in BAND_NAMES:
                    forecast = np.fft.irfft2(forecast_h * masks[band])
                    result = normalized_energy_components(
                        truth_bands[band][case],
                        forecast,
                        normalizations[band],
                    )
                    for lead_day in range(forecast.shape[1]):
                        rows.append(
                            {
                                "model": model,
                                "window_steps": window,
                                "window_days": window / coarse_steps_per_day,
                                "split": (
                                    "selection" if case < selection_cases else "test"
                                ),
                                "case": case,
                                "lead_day": lead_day,
                                "band": band,
                                "score": float(result["score"][lead_day]),
                                "accuracy": float(result["accuracy"][lead_day]),
                                "dispersion": float(result["dispersion"][lead_day]),
                                "ensemble_mean_rmse": float(
                                    result["ensemble_mean_rmse"][lead_day]
                                ),
                                "ensemble_members": int(forecast_h.shape[0]),
                            }
                        )
                completed += 1
                if completed % 25 == 0 or completed == total:
                    print(f"Scored {completed}/{total} forecast files")
    return pd.DataFrame.from_records(rows)


def make_bootstrap_indices(args, n_cases):
    split_sizes = {
        "selection": args.selection_cases,
        "test": n_cases - args.selection_cases,
    }
    return {
        split: circular_block_bootstrap_indices(
            count,
            args.bootstrap_samples,
            min(args.bootstrap_block_size, count),
            args.seed + index,
        )
        for index, (split, count) in enumerate(split_sizes.items())
    }


def summarize_scores(case_scores, bootstrap_indices):
    group_columns = ["model", "window_steps", "window_days", "split", "band", "lead_day"]
    rows = []
    for keys, group in case_scores.groupby(group_columns, sort=True):
        group = group.sort_values("case")
        values = group["score"].to_numpy()
        split = keys[3]
        low, high = bootstrap_mean_interval(values, bootstrap_indices[split])
        row = dict(zip(group_columns, keys))
        row.update(
            mean_score=float(values.mean()),
            median_score=float(np.median(values)),
            std_score=float(values.std(ddof=1)),
            ci95_low=low,
            ci95_high=high,
            n_cases=int(values.size),
        )
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def select_checkpoints(case_scores, start_day):
    selection = case_scores[
        (case_scores["split"] == "selection")
        & (case_scores["band"].isin(["low", "middle", "high"]))
        & (case_scores["lead_day"] >= start_day)
    ]
    if selection.empty:
        raise RuntimeError(
            f"No selection scores at or after lead day {start_day}"
        )
    table = (
        selection.groupby(["model", "window_steps", "window_days"], as_index=False)
        ["score"].mean()
        .rename(columns={"score": "selection_objective"})
    )
    table["rank"] = table.groupby("model")["selection_objective"].rank(
        method="min"
    ).astype(int)
    table["selected"] = table["rank"] == 1
    return table.sort_values(["model", "rank", "window_steps"])


def horizon_summary(case_scores, start_day, bootstrap_indices):
    test = case_scores[
        (case_scores["split"] == "test")
        & (case_scores["band"].isin(["low", "middle", "high"]))
        & (case_scores["lead_day"] >= start_day)
    ]
    per_case = (
        test.groupby(
            ["model", "window_steps", "window_days", "case"], as_index=False
        )["score"].mean()
    )
    rows = []
    for keys, group in per_case.groupby(
        ["model", "window_steps", "window_days"], sort=True
    ):
        values = group.sort_values("case")["score"].to_numpy()
        low, high = bootstrap_mean_interval(values, bootstrap_indices["test"])
        rows.append(
            {
                "model": keys[0],
                "window_steps": keys[1],
                "window_days": keys[2],
                "mean_balanced_score": float(values.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "n_test_cases": int(values.size),
            }
        )
    return pd.DataFrame(rows)


def selected_comparison(case_scores, selections, bootstrap_indices):
    selected_windows = {
        row.model: int(row.window_steps)
        for row in selections[selections["selected"]].itertuples()
    }
    chosen = case_scores[
        (case_scores["split"] == "test")
        & case_scores.apply(
            lambda row: row["window_steps"] == selected_windows[row["model"]],
            axis=1,
        )
    ]
    leads = sorted(set([10, 20, 30]).intersection(chosen["lead_day"].unique()))
    rows = []
    for band in BAND_NAMES:
        for lead in leads:
            subset = chosen[
                (chosen["band"] == band) & (chosen["lead_day"] == lead)
            ]
            pivot = subset.pivot(index="case", columns="model", values="score")
            if not {"deterministic", "stochastic"}.issubset(pivot.columns):
                continue
            difference = (
                pivot["stochastic"] - pivot["deterministic"]
            ).to_numpy()
            low, high = bootstrap_mean_interval(
                difference, bootstrap_indices["test"]
            )
            rows.append(
                {
                    "band": band,
                    "lead_day": lead,
                    "deterministic_window_steps": selected_windows["deterministic"],
                    "stochastic_window_steps": selected_windows["stochastic"],
                    "deterministic_mean_score": float(
                        pivot["deterministic"].mean()
                    ),
                    "stochastic_mean_score": float(pivot["stochastic"].mean()),
                    "stochastic_minus_deterministic": float(difference.mean()),
                    "difference_ci95_low": low,
                    "difference_ci95_high": high,
                }
            )
    return pd.DataFrame(rows)


def plot_multiscale_lead(summary, selections, output):
    selected_windows = {
        row.model: int(row.window_steps)
        for row in selections[selections["selected"]].itertuples()
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, band in zip(axes.flat, BAND_NAMES):
        for model in ("deterministic", "stochastic"):
            data = summary[
                (summary["split"] == "test")
                & (summary["band"] == band)
                & (summary["model"] == model)
                & (summary["window_steps"] == selected_windows[model])
            ].sort_values("lead_day")
            label = f"{model.capitalize()} ({selected_windows[model] / 12:g} d training)"
            ax.plot(
                data["lead_day"], data["mean_score"],
                color=MODEL_COLOURS[model], linewidth=2, label=label,
            )
            ax.fill_between(
                data["lead_day"], data["ci95_low"], data["ci95_high"],
                color=MODEL_COLOURS[model], alpha=0.18, linewidth=0,
            )
        ax.set_title(BAND_LABELS[band])
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Forecast lead (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized fair energy score")
    fig.suptitle("Locked-test forecast error by spatial scale", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_horizon_saturation(horizon, selections, output):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for model in ("deterministic", "stochastic"):
        data = horizon[horizon["model"] == model].sort_values("window_days")
        ax.plot(
            data["window_days"], data["mean_balanced_score"], marker="o",
            linewidth=2, color=MODEL_COLOURS[model], label=model.capitalize(),
        )
        ax.fill_between(
            data["window_days"], data["ci95_low"], data["ci95_high"],
            color=MODEL_COLOURS[model], alpha=0.16, linewidth=0,
        )
        selected = selections[
            (selections["model"] == model) & selections["selected"]
        ].iloc[0]
        selected_test = data[data["window_steps"] == selected["window_steps"]]
        ax.scatter(
            selected_test["window_days"], selected_test["mean_balanced_score"],
            s=130, facecolors="none", edgecolors=MODEL_COLOURS[model],
            linewidths=2.2, zorder=5,
        )
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("Online training horizon (days)")
    ax.set_ylabel("Days 10–30 balanced multiscale score")
    ax.set_title("Does longer online training continue to help?", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_scale_horizon_heatmap(case_scores, start_day, output):
    data = case_scores[
        (case_scores["split"] == "test")
        & (case_scores["band"].isin(["low", "middle", "high"]))
        & (case_scores["lead_day"] >= start_day)
    ]
    aggregated = (
        data.groupby(["model", "window_steps", "window_days", "band"], as_index=False)
        ["score"].mean()
    )
    models = ("deterministic", "stochastic")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    images = []
    matrices = []
    for model in models:
        model_data = aggregated[aggregated["model"] == model]
        pivot = model_data.pivot(
            index="window_days", columns="band", values="score"
        ).sort_index()[["low", "middle", "high"]]
        baseline = pivot.iloc[0]
        improvement = 100.0 * (baseline - pivot) / baseline
        matrices.append((pivot, improvement))
    limit = max(np.nanmax(np.abs(item[1].to_numpy())) for item in matrices)
    limit = max(limit, 1.0)
    for ax, model, (pivot, improvement) in zip(axes, models, matrices):
        image = ax.imshow(
            improvement.to_numpy(), aspect="auto", cmap="RdBu_r",
            vmin=-limit, vmax=limit,
        )
        images.append(image)
        ax.set_xticks(range(3), ["Large", "Intermediate", "Near cutoff"])
        ax.set_yticks(range(len(pivot.index)), [f"{value:g}" for value in pivot.index])
        ax.set_title(model.capitalize())
        ax.set_xlabel("Spatial scale")
        for row in range(improvement.shape[0]):
            for col in range(improvement.shape[1]):
                value = improvement.iloc[row, col]
                colour = "white" if abs(value) > 0.55 * limit else "black"
                ax.text(col, row, f"{value:+.1f}%", ha="center", va="center", color=colour, fontsize=8)
    axes[0].set_ylabel("Online training horizon (days)")
    colourbar = fig.colorbar(images[0], ax=axes, fraction=0.035, pad=0.04)
    colourbar.set_label("Improvement over shortest-horizon checkpoint")
    fig.suptitle(
        f"Scale-specific benefit of training horizon, test days {start_day}–30",
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.9, bottom=0.12, top=0.86, wspace=0.18)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary_markdown(path, selections, horizon, comparison, args, n_cases):
    lines = [
        "# Focused weather-evaluation summary",
        "",
        "The fixed selection objective is the mean normalized fair energy score "
        f"across low, middle, and high spatial bands over lead days "
        f"{args.selection_start_day}–30.",
        "",
        f"Cases 0–{args.selection_cases - 1} select the training horizon; "
        f"cases {args.selection_cases}–{n_cases - 1} are used for reporting.",
        "",
        "## Selected horizons",
        "",
    ]
    for row in selections[selections["selected"]].itertuples():
        lines.append(
            f"- {row.model.capitalize()}: {row.window_steps} coarse steps "
            f"({row.window_days:g} days), selection score "
            f"{row.selection_objective:.6g}."
        )
    lines.extend(["", "## Horizon saturation", ""])
    for model in ("deterministic", "stochastic"):
        data = horizon[horizon["model"] == model].sort_values("window_steps")
        best = data.loc[data["mean_balanced_score"].idxmin()]
        threshold = best["mean_balanced_score"] * 1.02
        near_best = data[data["mean_balanced_score"] <= threshold].iloc[0]
        lines.append(
            f"- {model.capitalize()}: best locked-test mean occurs at "
            f"{best.window_days:g} days; the shortest horizon within 2% of "
            f"that value is {near_best.window_days:g} days."
        )
    if not comparison.empty:
        lines.extend(["", "## Selected-model differences", ""])
        for row in comparison[comparison["lead_day"] == 30].itertuples():
            direction = "lower" if row.stochastic_minus_deterministic < 0 else "higher"
            lines.append(
                f"- Day 30, {BAND_LABELS[row.band].lower()}: stochastic score is "
                f"{abs(row.stochastic_minus_deterministic):.4g} {direction} than "
                f"deterministic (95% block-bootstrap interval "
                f"{row.difference_ci95_low:.4g} to {row.difference_ci95_high:.4g})."
            )
    lines.extend(
        [
            "",
            "## Interpretation limit",
            "",
            "There is one verifying truth trajectory per initial condition. The "
            "stochastic score is therefore a forecast-distribution score averaged "
            "over cases, not proof that the ensemble is conditionally calibrated. "
            "No rank histogram or grid-point pseudo-replication is used.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    if args.selection_cases < 2:
        raise ValueError("--selection-cases must be at least 2")

    model_dirs = {
        "deterministic": resolve_model_dir(
            args.deterministic_workspace, args.deterministic_model_name
        ),
        "stochastic": resolve_model_dir(
            args.stochastic_workspace, args.stochastic_model_name
        ),
    }
    windows, n_cases, metadata = inspect_forecasts(model_dirs)
    if n_cases - args.selection_cases < 2:
        raise ValueError(
            "At least two locked-test cases must remain after selection"
        )

    output = args.output_dir.resolve()
    csv_dir = output / "csv"
    figure_dir = output / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    print(f"Windows: {windows}")
    print(f"Cases: {n_cases} ({args.selection_cases} selection, {n_cases - args.selection_cases} test)")
    print(f"Forecast metadata: {metadata}")

    reference_h, forecast_steps, validation_path = load_reference(
        args.data_dir.resolve(),
        n_cases,
        metadata["deterministic"]["times"],
        args.coarse_steps_per_day,
        metadata["deterministic"]["n_y"],
    )
    expected_shape = (
        metadata["deterministic"]["layers"],
        metadata["deterministic"]["n_y"],
        metadata["deterministic"]["n_x_rfft"],
    )
    if reference_h.shape[-3:] != expected_shape:
        raise RuntimeError(
            f"Reference shape {reference_h.shape[-3:]} does not match {expected_shape}"
        )

    masks = radial_scale_masks(
        metadata["deterministic"]["n_y"],
        metadata["deterministic"]["n_x_rfft"],
    )
    truth_bands, normalizations = build_truth_bands(
        reference_h, masks, args.selection_cases
    )
    del reference_h

    case_scores = score_all_forecasts(
        model_dirs,
        windows,
        n_cases,
        args.selection_cases,
        masks,
        truth_bands,
        normalizations,
        args.coarse_steps_per_day,
    )
    bootstrap_indices = make_bootstrap_indices(args, n_cases)
    summary = summarize_scores(case_scores, bootstrap_indices)
    selections = select_checkpoints(case_scores, args.selection_start_day)
    horizons = horizon_summary(
        case_scores, args.selection_start_day, bootstrap_indices
    )
    comparison = selected_comparison(
        case_scores, selections, bootstrap_indices
    )

    case_scores.to_csv(csv_dir / "case_scores.csv", index=False)
    summary.to_csv(csv_dir / "summary_scores.csv", index=False)
    selections.to_csv(csv_dir / "checkpoint_selection.csv", index=False)
    horizons.to_csv(csv_dir / "horizon_saturation.csv", index=False)
    comparison.to_csv(csv_dir / "selected_model_comparison.csv", index=False)

    plot_multiscale_lead(
        summary, selections, figure_dir / "01_multiscale_score_vs_lead.png"
    )
    plot_horizon_saturation(
        horizons, selections, figure_dir / "02_training_horizon_saturation.png"
    )
    plot_scale_horizon_heatmap(
        case_scores,
        args.selection_start_day,
        figure_dir / "03_scale_horizon_heatmap.png",
    )
    write_summary_markdown(
        output / "evaluation_summary.md",
        selections,
        horizons,
        comparison,
        args,
        n_cases,
    )

    manifest = {
        "evaluation": "pruned_ross_inspired_weather",
        "primary_question": (
            "How do spatial scale and online training horizon affect "
            "deterministic and stochastic weather skill?"
        ),
        "selection_objective": (
            "mean normalized fair energy score over low/middle/high bands "
            f"and lead days {args.selection_start_day}-30"
        ),
        "data_dir": str(args.data_dir.resolve()),
        "validation_file": str(validation_path),
        "model_dirs": {key: str(value) for key, value in model_dirs.items()},
        "model_names": {
            "deterministic": args.deterministic_model_name,
            "stochastic": args.stochastic_model_name,
        },
        "output_dir": str(output),
        "windows": windows,
        "n_cases": n_cases,
        "selection_cases": list(range(args.selection_cases)),
        "test_cases": list(range(args.selection_cases, n_cases)),
        "forecast_steps": forecast_steps,
        "coarse_steps_per_day": args.coarse_steps_per_day,
        "bands": {
            "low": "radial k <= 1/3 Nyquist",
            "middle": "1/3 < radial k <= 2/3 Nyquist",
            "high": "radial k > 2/3 Nyquist, including corner modes",
        },
        "layer_rms_from_selection_truth": {
            key: value.tolist() for key, value in normalizations.items()
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "block_size_cases": args.bootstrap_block_size,
            "seed": args.seed,
        },
        "forecast_metadata": metadata,
        "interpretation_limit": (
            "One truth trajectory per initial condition; results do not by "
            "themselves establish conditional ensemble calibration."
        ),
    }
    (output / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("\nSelected horizons")
    print(
        selections[selections["selected"]][
            ["model", "window_steps", "window_days", "selection_objective"]
        ].to_string(index=False)
    )
    print(f"\nEvaluation complete: {output}")


if __name__ == "__main__":
    main()
