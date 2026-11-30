"""Diagnose when, where, and how deterministic QG forecasts fail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qg_closure.analysis.failure_atlas import (
    BAND_NAMES,
    LAYER_NAMES,
    field_skill,
    invert_qh,
    radial_coordinates,
    radial_masks,
    real_fields,
    shell_sums,
    sustained_first_day,
)
from qg_closure.analysis.weather_evaluation import normalized_energy_components


KNOWN_MODEL_LABELS = {
    "no_closure": "No closure",
    "cnn": "CNN",
    "standard_fno": "Standard FNO",
    "m28w7_fno": "FNO m28w7",
    "local_fno": "Local FNO",
    "m16w24_bf16_fno": "FNO m16w24 BF16",
    "m16w24_fp32_fno": "FNO m16w24 FP32",
    "m32w12_fno": "FNO m32w12",
    "stochastic_cnn": "Stochastic CNN",
    "stochastic_fno": "Stochastic FNO",
    "stochastic_fno_fp32": "Stochastic FNO FP32",
    "deterministic_cnn_ensemble": "Deterministic CNN + inference noise",
    "deterministic_fno_fp32_ensemble": "Deterministic FNO FP32 + inference noise",
}
KNOWN_MODEL_COLOURS = {
    "no_closure": "#777777",
    "cnn": "#2868B2",
    "standard_fno": "#6F4E9C",
    "m28w7_fno": "#E17C05",
    "local_fno": "#2A9D6F",
    "m16w24_bf16_fno": "#D45087",
    "m16w24_fp32_fno": "#008695",
    "m32w12_fno": "#A05195",
    "stochastic_cnn": "#2868B2",
    "stochastic_fno": "#6F4E9C",
    "stochastic_fno_fp32": "#D45087",
    "deterministic_cnn_ensemble": "#E17C05",
    "deterministic_fno_fp32_ensemble": "#008695",
}
MODEL_LABELS = {}
MODEL_COLOURS = {}
FIELD_BANDS = tuple(
    [(field, band) for field in ("q", "psi") for band in BAND_NAMES]
    + [("velocity", "full")]
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a deterministic QG forecast failure atlas."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--forecast-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--consecutive-days", type=int, default=3)
    return parser.parse_args()


def configure_model_styles(models):
    """Configure plotting labels and colours from the forecast manifest."""
    if not models or models[0] != "no_closure":
        raise ValueError("The first model must be the automatic no_closure control")
    if len(models) != len(set(models)):
        raise ValueError(f"Model IDs must be unique: {models}")

    fallback_colours = plt.get_cmap("tab20").colors
    MODEL_LABELS.clear()
    MODEL_COLOURS.clear()
    fallback_index = 0
    for model in models:
        MODEL_LABELS[model] = KNOWN_MODEL_LABELS.get(
            model, model.replace("_", " ").title()
        )
        if model in KNOWN_MODEL_COLOURS:
            MODEL_COLOURS[model] = KNOWN_MODEL_COLOURS[model]
        else:
            MODEL_COLOURS[model] = fallback_colours[
                fallback_index % len(fallback_colours)
            ]
            fallback_index += 1


def finite_quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (np.nan,) * 5 + (0,)
    return (
        float(finite.mean()),
        float(np.median(finite)),
        float(np.quantile(finite, 0.05)),
        float(np.quantile(finite, 0.95)),
        float(finite.std()),
        int(finite.size),
    )


def truth_normalizations(reference_h, masks, inversion, ikx, iky):
    normalizations = {}
    for band in BAND_NAMES:
        masked = reference_h * masks[band]
        ph = invert_qh(masked, inversion)
        q = np.fft.irfft2(masked)
        psi = np.fft.irfft2(ph)
        normalizations[("q", band)] = np.sqrt(
            np.mean(q ** 2, axis=(0, 1, 3, 4))
        )
        normalizations[("psi", band)] = np.sqrt(
            np.mean(psi ** 2, axis=(0, 1, 3, 4))
        )
        if band == "full":
            u = np.fft.irfft2(-iky * ph)
            v = np.fft.irfft2(ikx * ph)
            normalizations[("velocity", "full")] = np.sqrt(
                np.mean(np.stack((u, v), axis=3) ** 2, axis=(0, 1, 3, 4, 5))
            )
    return normalizations


def append_daily_rows(rows, model, metric_arrays, days):
    for (field, band), values in metric_arrays.items():
        for layer_index, layer in enumerate(LAYER_NAMES):
            for day_index, day in enumerate(days):
                for metric_index, metric in enumerate(
                    ("nrmse", "correlation", "amplitude_ratio")
                ):
                    mean, median, p05, p95, std, finite = finite_quantiles(
                        values[:, day_index, layer_index, metric_index]
                    )
                    rows.append(
                        {
                            "model": model,
                            "field": field,
                            "band": band,
                            "layer": layer,
                            "lead_day": int(day),
                            "metric": metric,
                            "mean": mean,
                            "median": median,
                            "p05": p05,
                            "p95": p95,
                            "std": std,
                            "finite_cases": finite,
                        }
                    )


def append_probabilistic_rows(rows, model, component_arrays, days, members):
    for band, metrics in component_arrays.items():
        for metric, values in metrics.items():
            for day_index, day in enumerate(days):
                mean, median, p05, p95, std, finite = finite_quantiles(
                    values[:, day_index]
                )
                rows.append(
                    {
                        "model": model,
                        "band": band,
                        "lead_day": int(day),
                        "metric": metric,
                        "mean": mean,
                        "median": median,
                        "p05": p05,
                        "p95": p95,
                        "std": std,
                        "finite_cases": finite,
                        "ensemble_members": int(members),
                    }
                )


def append_break_rows(
    rows,
    model,
    metric_arrays,
    numerical_days,
    baseline_nrmse,
    lead_days,
    consecutive,
):
    for (field, band), values in metric_arrays.items():
        for case in range(values.shape[0]):
            for layer_index, layer in enumerate(LAYER_NAMES):
                nrmse = values[case, :, layer_index, 0]
                correlation = values[case, :, layer_index, 1]
                finite = np.isfinite(nrmse) & np.isfinite(correlation)

                def first(condition):
                    value = sustained_first_day(condition & finite, consecutive)
                    return np.nan if value is None else value

                worse = np.full_like(finite, False)
                if baseline_nrmse is not None:
                    baseline = baseline_nrmse[(field, band)][case, :, layer_index]
                    worse = nrmse > baseline
                rows.append(
                    {
                        "model": model,
                        "case": case,
                        "field": field,
                        "band": band,
                        "layer": layer,
                        "lead_days": lead_days,
                        "correlation_below_0_9_day": first(correlation < 0.9),
                        "correlation_below_0_6_day": first(correlation < 0.6),
                        "nrmse_above_1_day": first(nrmse > 1.0),
                        "joint_break_day": first(
                            (correlation < 0.6) & (nrmse > 1.0)
                        ),
                        "worse_than_no_closure_day": (
                            first(worse) if baseline_nrmse is not None else np.nan
                        ),
                        "first_nonfinite_day": (
                            np.nan if numerical_days[case] is None
                            else numerical_days[case]
                        ),
                    }
                )


def summarize_breaks(breaks):
    rows = []
    group_cols = ["model", "field", "band", "layer"]
    for keys, group in breaks.groupby(group_cols, sort=True):
        values = group["joint_break_day"].dropna().to_numpy(dtype=float)
        total = len(group)
        ordered = np.sort(values)
        median_rank = int(np.ceil(total / 2.0)) - 1
        censor_aware_median = (
            float(ordered[median_rank])
            if ordered.size > median_rank else np.nan
        )
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "cases": total,
                "cases_broken": int(values.size),
                "fraction_broken_by_end": float(values.size / total),
                "median_break_day_if_reached": censor_aware_median,
                "median_break_day_among_broken": (
                    float(np.median(values)) if values.size else np.nan
                ),
                "p25_break_day_among_broken": (
                    float(np.quantile(values, 0.25)) if values.size else np.nan
                ),
                "p75_break_day_among_broken": (
                    float(np.quantile(values, 0.75)) if values.size else np.nan
                ),
                "numerical_failures": int(group["first_nonfinite_day"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_daily_skill(daily, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for column, layer in enumerate(LAYER_NAMES):
        for row, metric in enumerate(("correlation", "nrmse")):
            ax = axes[row, column]
            for model in MODEL_LABELS:
                data = daily[
                    (daily.model == model)
                    & (daily.field == "q")
                    & (daily.band == "full")
                    & (daily.layer == layer)
                    & (daily.metric == metric)
                ].sort_values("lead_day")
                ax.plot(
                    data.lead_day,
                    data["median"],
                    color=MODEL_COLOURS[model],
                    label=MODEL_LABELS[model],
                    linewidth=2,
                )
                ax.fill_between(
                    data.lead_day,
                    data.p05,
                    data.p95,
                    color=MODEL_COLOURS[model],
                    alpha=0.08,
                    linewidth=0,
                )
            ax.grid(alpha=0.25)
            ax.set_title(f"{layer.capitalize()} layer")
            if metric == "correlation":
                ax.axhline(0.6, color="black", linestyle="--", linewidth=1)
                ax.set_ylabel("PV pattern correlation")
                ax.set_ylim(-0.1, 1.05)
            else:
                ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
                ax.set_ylabel("PV normalized RMSE")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Forecast lead (days)")
    fig.suptitle("Weather skill loss: median and 5–95% case range", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_break_horizons(breaks, lead_days, output):
    selected = breaks[(breaks.field == "q") & (breaks.band == "full")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    days = np.arange(lead_days + 1)
    for ax, layer in zip(axes, LAYER_NAMES):
        layer_data = selected[selected.layer == layer]
        for model in MODEL_LABELS:
            values = layer_data[layer_data.model == model].joint_break_day.to_numpy()
            still_skillful = np.array(
                [np.mean(np.isnan(values) | (values > day)) for day in days]
            )
            ax.step(
                days,
                still_skillful,
                where="post",
                color=MODEL_COLOURS[model],
                linewidth=2,
                label=MODEL_LABELS[model],
            )
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{layer.capitalize()} layer")
        ax.set_xlabel("Forecast lead (days)")
        ax.set_xlim(0, lead_days)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fraction of cases not yet broken")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "PV skill survival: break requires correlation < 0.6 and normalized RMSE > 1 for 3 days",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_wavenumber_heatmaps(wavenumber, lead_days, output):
    models = list(MODEL_LABELS)
    fig, axes = plt.subplots(
        len(models), 1,
        figsize=(11, max(6, 2.2 * len(models))),
        sharex=True,
        sharey=True,
    )
    image = None
    for ax, model in zip(axes, models):
        data = wavenumber[(wavenumber.model == model) & (wavenumber.k <= 32)]
        pivot = data.pivot_table(
            index="k", columns="lead_day", values="q_coherence", aggfunc="mean"
        ).sort_index()
        image = ax.imshow(
            pivot.to_numpy(),
            origin="lower",
            aspect="auto",
            extent=(0, lead_days, float(pivot.index.min()), float(pivot.index.max())),
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        ax.set_ylabel("k")
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=10)
    axes[-1].set_xlabel("Forecast lead (days)")
    colourbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colourbar.set_label("PV Fourier coherence")
    fig.suptitle("Where phase information is lost", fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.9, bottom=0.06, top=0.94, hspace=0.28)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_physical_drift(physical, output):
    def log_ratio(values):
        values = np.asarray(values, dtype=np.float64)
        logged = np.full_like(values, np.nan)
        positive = values > 0
        logged[positive] = np.log10(values[positive])
        return logged

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, metric, title in (
        (axes[0, 0], "height_weighted_eke_ratio", "Total kinetic energy"),
        (axes[0, 1], "near_cutoff_eke_fraction_ratio", "Near-cutoff energy fraction"),
        (axes[1, 0], "upper_pv_variance_ratio", "Upper-layer PV variance"),
        (axes[1, 1], "lower_pv_variance_ratio", "Lower-layer PV variance"),
    ):
        for model in MODEL_LABELS:
            data = physical[
                (physical.model == model) & (physical.metric == metric)
            ].sort_values("lead_day")
            median = log_ratio(data["median"])
            p05 = log_ratio(data.p05)
            p95 = log_ratio(data.p95)
            ax.plot(
                data.lead_day, median,
                color=MODEL_COLOURS[model], linewidth=2,
                label=MODEL_LABELS[model],
            )
            ax.fill_between(
                data.lead_day, p05, p95,
                color=MODEL_COLOURS[model], alpha=0.08, linewidth=0,
            )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel("log10(forecast / truth)")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(
        "Physical-statistics drift after trajectories separate",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_probabilistic_skill(probabilistic, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, band in zip(axes.flat, BAND_NAMES):
        for model in MODEL_LABELS:
            data = probabilistic[
                (probabilistic.model == model)
                & (probabilistic.band == band)
                & (probabilistic.metric == "score")
            ].sort_values("lead_day")
            ax.plot(
                data.lead_day, data["median"],
                color=MODEL_COLOURS[model], linewidth=2,
                label=MODEL_LABELS[model],
            )
            ax.fill_between(
                data.lead_day, data.p05, data.p95,
                color=MODEL_COLOURS[model], alpha=0.08, linewidth=0,
            )
        ax.set_title(f"{band.capitalize()} scales")
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel("Normalized fair energy score")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(
        "Probabilistic forecast quality by spatial scale",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_worst_cases(selections, forecast_root, reference_h, output):
    models = list(MODEL_LABELS)
    fig, axes = plt.subplots(len(models), 3, figsize=(10.5, 3.0 * len(models)))
    for row, model in enumerate(models):
        case, day = selections[model]
        forecast_h = np.load(
            forecast_root / model / f"qh_{case}.npy"
        ).mean(axis=0)
        truth = np.fft.irfft2(reference_h[case, day])[0]
        forecast = np.fft.irfft2(forecast_h[day])[0]
        error = forecast - truth
        field_limit = np.quantile(np.abs(np.concatenate((truth.ravel(), forecast.ravel()))), 0.99)
        error_limit = np.quantile(np.abs(error), 0.99)
        for column, (values, title, limit) in enumerate(
            ((truth, "Truth", field_limit), (forecast, "Forecast", field_limit), (error, "Error", error_limit))
        ):
            image = axes[row, column].imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, origin="lower")
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(title)
            fig.colorbar(image, ax=axes[row, column], fraction=0.046, pad=0.02)
        axes[row, 0].set_ylabel(
            f"{MODEL_LABELS[model]} mean\ncase {case}, day {day}"
        )
    fig.suptitle(
        "Earliest upper-layer PV break (or worst finite case if none)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary(path, daily, summary, physical, lead_days):
    lines = [
        "# QG failure atlas",
        "",
        "A weather break is the first of three consecutive days with PV pattern "
        "correlation below 0.6 and normalized RMSE above 1. Numerical failure "
        "and physical drift are reported separately. Cases that do not break by "
        "the final lead are treated as right-censored, not as observed failures.",
        "",
        "## Weather break horizons",
        "",
    ]
    full = summary[(summary.field == "q") & (summary.band == "full")]
    for model in MODEL_LABELS:
        lines.append(f"### {MODEL_LABELS[model]}")
        for layer in LAYER_NAMES:
            row = full[(full.model == model) & (full.layer == layer)].iloc[0]
            median_horizon = (
                f"day {row.median_break_day_if_reached:.1f}"
                if np.isfinite(row.median_break_day_if_reached)
                else f"later than day {lead_days}"
            )
            lines.append(
                f"- {layer.capitalize()} layer: {row.fraction_broken_by_end:.0%} "
                f"of cases broke by day {lead_days}; median failure horizon is "
                f"{median_horizon}."
            )
        final = daily[
            (daily.model == model) & (daily.field == "q")
            & (daily.band == "full") & (daily.lead_day == lead_days)
            & (daily.metric.isin(["correlation", "nrmse"]))
        ]
        for layer in LAYER_NAMES:
            corr = final[(final.layer == layer) & (final.metric == "correlation")]["median"].iloc[0]
            nrmse = final[(final.layer == layer) & (final.metric == "nrmse")]["median"].iloc[0]
            lines.append(
                f"- Day {lead_days} {layer} PV: median correlation {corr:.3f}, "
                f"normalized RMSE {nrmse:.3f}."
            )
        eke = physical[
            (physical.model == model)
            & (physical.metric == "height_weighted_eke_ratio")
            & (physical.lead_day == lead_days)
        ]["median"].iloc[0]
        lines.append(f"- Day {lead_days} median total-EKE ratio: {eke:.3f}.")
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "Pointwise weather metrics use the ensemble-mean trajectory and are "
            "meaningful only while it retains phase agreement with truth. Physical "
            "diagnostics average member-level energy and variance within each case, "
            "so ensemble averaging cannot create an artificial energy deficit. "
            "After phase decorrelation these diagnostics describe physical realism, "
            "not event-by-event predictability.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    manifest_path = args.forecast_dir.resolve() / "forecast_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing forecast manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    models = manifest["models"]
    configure_model_styles(models)
    member_counts = {
        model: int(manifest.get("model_member_counts", {}).get(model, 1))
        for model in models
    }
    n_cases = int(manifest["n_cases"])
    lead_days = int(manifest["lead_days"])
    steps_per_day = int(manifest["steps_per_day"])
    lead_steps = int(manifest["lead_steps"])
    n_times = lead_days + 1
    days = np.arange(n_times)

    # Imports are local so --help and unit tests remain NumPy-only.
    from qg_closure.core.model import Model
    from qg_closure.utils import coarsen_model

    data_root = args.data_dir.resolve() / "nx1024"
    fine = Model.load(str(data_root / "m.pkl"))
    coarse = coarsen_model(fine, factor=fine.grid.n_x // 64)
    spectral_filter = np.asarray(coarse.mechanisms["spectral_filter"].exp_filter)
    inversion = np.asarray(coarse.grid.A)
    ikx = np.asarray(coarse.grid.ikx)
    iky = np.asarray(coarse.grid.iky)
    wv2 = np.asarray(coarse.grid.wv2)
    heights = np.asarray([coarse.grid.H_1, coarse.grid.H_2], dtype=np.float64)

    validation = np.load(data_root / "validation_data.npy", mmap_mode="r")
    offsets = np.arange(n_times) * steps_per_day
    reference_h = np.stack(
        [
            np.asarray(validation[case * lead_steps + offsets])
            for case in range(n_cases)
        ]
    ).astype(np.complex64, copy=False)
    reference_h *= spectral_filter

    masks = radial_masks(64, 33)
    radial, shell, rfft_weight = radial_coordinates(64, 33)
    max_shell = int(shell.max())
    normalizations = truth_normalizations(
        reference_h, masks, inversion, ikx, iky
    )

    output = args.output_dir.resolve()
    csv_dir = output / "csv"
    figure_dir = output / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    daily_rows = []
    break_rows = []
    wavenumber_rows = []
    physical_rows = []
    probabilistic_rows = []
    baseline_nrmse = None
    worst_case_selections = {}

    forecast_root = args.forecast_dir.resolve() / "forecasts"
    for model in models:
        print(f"Scoring {MODEL_LABELS[model]}")
        metric_arrays = {
            key: np.full((n_cases, n_times, 2, 3), np.nan, dtype=np.float64)
            for key in FIELD_BANDS
        }
        physical_values = {
            "height_weighted_eke_ratio": np.full((n_cases, n_times), np.nan),
            "near_cutoff_eke_fraction_ratio": np.full((n_cases, n_times), np.nan),
            "upper_pv_variance_ratio": np.full((n_cases, n_times), np.nan),
            "lower_pv_variance_ratio": np.full((n_cases, n_times), np.nan),
        }
        probabilistic_values = {
            band: {
                metric: np.full((n_cases, n_times), np.nan)
                for metric in (
                    "score", "accuracy", "dispersion", "ensemble_mean_rmse"
                )
            }
            for band in BAND_NAMES
        }
        numerical_days = []
        cross_sum = np.zeros((n_times, 2, max_shell + 1), dtype=np.complex128)
        mean_forecast_power = np.zeros(
            (n_times, 2, max_shell + 1), dtype=np.float64
        )
        forecast_power = np.zeros((n_times, 2, max_shell + 1), dtype=np.float64)
        truth_power = np.zeros_like(forecast_power)
        error_power = np.zeros_like(forecast_power)
        forecast_eke = np.zeros_like(forecast_power)
        truth_eke = np.zeros_like(forecast_power)

        for case in range(n_cases):
            path = forecast_root / model / f"qh_{case}.npy"
            forecast_file = np.load(path)
            expected = (member_counts[model], n_times, 2, 64, 33)
            if forecast_file.shape != expected:
                raise RuntimeError(f"Unexpected shape {forecast_file.shape} in {path}")
            forecast_members_h = forecast_file
            forecast_h = forecast_members_h.mean(axis=0)
            truth_h = reference_h[case]
            finite_by_day = np.isfinite(forecast_members_h).all(
                axis=(0, 2, 3, 4)
            )
            failed_days = np.flatnonzero(~finite_by_day)
            numerical_days.append(
                None if failed_days.size == 0 else int(failed_days[0])
            )

            full_truth = truth_ph = forecast_members_ph = None
            for band in BAND_NAMES:
                truth_band_h = truth_h * masks[band]
                forecast_band_h = forecast_h * masks[band]
                forecast_members_band_h = forecast_members_h * masks[band]
                truth_q, truth_psi, truth_velocity, band_truth_ph = real_fields(
                    truth_band_h, inversion, ikx, iky
                )
                forecast_q, forecast_psi, forecast_velocity, band_forecast_ph = real_fields(
                    forecast_band_h, inversion, ikx, iky
                )
                member_forecast_q = np.fft.irfft2(forecast_members_band_h)
                if np.isfinite(member_forecast_q).all():
                    components = normalized_energy_components(
                        truth_q,
                        member_forecast_q,
                        normalizations[("q", band)],
                    )
                    for metric, values in components.items():
                        probabilistic_values[band][metric][case] = values
                for field, truth_field, forecast_field, axes in (
                    ("q", truth_q, forecast_q, (2, 3)),
                    ("psi", truth_psi, forecast_psi, (2, 3)),
                ):
                    values = field_skill(
                        truth_field,
                        forecast_field,
                        normalizations[(field, band)],
                        spatial_axes=axes,
                    )
                    metric_arrays[(field, band)][case] = np.stack(values, axis=-1)
                if band == "full":
                    values = field_skill(
                        truth_velocity,
                        forecast_velocity,
                        normalizations[("velocity", "full")],
                        spatial_axes=(2, 3, 4),
                    )
                    metric_arrays[("velocity", "full")][case] = np.stack(values, axis=-1)
                    full_truth = truth_q
                    truth_ph = band_truth_ph
                    forecast_members_ph = invert_qh(
                        forecast_members_band_h, inversion
                    )

            pv_truth = np.mean(full_truth ** 2, axis=(-2, -1))
            pv_forecast = np.mean(
                np.fft.irfft2(forecast_members_h) ** 2,
                axis=(-2, -1),
            ).mean(axis=0)
            pv_ratio = np.divide(
                pv_forecast, pv_truth,
                out=np.full_like(pv_forecast, np.nan), where=pv_truth > 0,
            )
            physical_values["upper_pv_variance_ratio"][case] = pv_ratio[:, 0]
            physical_values["lower_pv_variance_ratio"][case] = pv_ratio[:, 1]

            truth_eke_density = (
                wv2[None, None] * np.abs(truth_ph) ** 2 * rfft_weight[None, None]
            )
            forecast_eke_density = (
                wv2[None, None, None]
                * np.abs(forecast_members_ph) ** 2
                * rfft_weight[None, None, None]
            )
            truth_layer_eke = truth_eke_density.sum(axis=(-2, -1))
            forecast_layer_eke = forecast_eke_density.sum(axis=(-2, -1))
            truth_total_eke = (truth_layer_eke * heights[None]).sum(axis=1) / heights.sum()
            forecast_total_eke = (
                (forecast_layer_eke * heights[None, None]).sum(axis=2)
                / heights.sum()
            ).mean(axis=0)
            physical_values["height_weighted_eke_ratio"][case] = np.divide(
                forecast_total_eke, truth_total_eke,
                out=np.full_like(forecast_total_eke, np.nan), where=truth_total_eke > 0,
            )
            high = masks["high"]
            truth_high = truth_eke_density[..., high].sum(axis=-1)
            forecast_high = forecast_eke_density[..., high].sum(axis=-1)
            truth_fraction = (truth_high * heights[None]).sum(axis=1) / np.maximum(
                (truth_layer_eke * heights[None]).sum(axis=1), 1e-30
            )
            forecast_fraction = (
                (forecast_high * heights[None, None]).sum(axis=2)
                / np.maximum(
                    (forecast_layer_eke * heights[None, None]).sum(axis=2),
                    1e-30,
                )
            ).mean(axis=0)
            physical_values["near_cutoff_eke_fraction_ratio"][case] = np.divide(
                forecast_fraction, truth_fraction,
                out=np.full_like(forecast_fraction, np.nan), where=truth_fraction > 0,
            )

            cross_sum += shell_sums(
                forecast_h * np.conj(truth_h), shell, rfft_weight
            )
            mean_forecast_power += shell_sums(
                np.abs(forecast_h) ** 2, shell, rfft_weight
            )
            forecast_power += shell_sums(
                np.abs(forecast_members_h) ** 2, shell, rfft_weight
            ).mean(axis=0)
            truth_power += shell_sums(np.abs(truth_h) ** 2, shell, rfft_weight)
            error_power += shell_sums(
                np.abs(forecast_members_h - truth_h[None]) ** 2,
                shell,
                rfft_weight,
            ).mean(axis=0)
            forecast_eke += shell_sums(
                wv2 * np.abs(forecast_members_ph) ** 2,
                shell,
                rfft_weight,
            ).mean(axis=0)
            truth_eke += shell_sums(wv2 * np.abs(truth_ph) ** 2, shell, rfft_weight)

        append_daily_rows(daily_rows, model, metric_arrays, days)
        append_break_rows(
            break_rows,
            model,
            metric_arrays,
            numerical_days,
            baseline_nrmse,
            lead_days,
            args.consecutive_days,
        )
        if model == "no_closure":
            baseline_nrmse = {
                key: values[..., 0].copy() for key, values in metric_arrays.items()
            }

        append_probabilistic_rows(
            probabilistic_rows,
            model,
            probabilistic_values,
            days,
            member_counts[model],
        )

        for metric, values in physical_values.items():
            for day_index, day in enumerate(days):
                mean, median, p05, p95, std, finite = finite_quantiles(
                    values[:, day_index]
                )
                physical_rows.append(
                    {
                        "model": model,
                        "lead_day": int(day),
                        "metric": metric,
                        "mean": mean,
                        "median": median,
                        "p05": p05,
                        "p95": p95,
                        "std": std,
                        "finite_cases": finite,
                    }
                )

        coherence = np.divide(
            np.abs(cross_sum),
            np.sqrt(mean_forecast_power * truth_power),
            out=np.full_like(forecast_power, np.nan),
            where=(mean_forecast_power > 0) & (truth_power > 0),
        )
        power_ratio = np.divide(
            forecast_power, truth_power,
            out=np.full_like(forecast_power, np.nan), where=truth_power > 0,
        )
        error_ratio = np.divide(
            error_power, truth_power,
            out=np.full_like(error_power, np.nan), where=truth_power > 0,
        )
        eke_ratio = np.divide(
            forecast_eke, truth_eke,
            out=np.full_like(forecast_eke, np.nan), where=truth_eke > 0,
        )
        for day_index, day in enumerate(days):
            for layer_index, layer in enumerate(LAYER_NAMES):
                for k_value in range(max_shell + 1):
                    wavenumber_rows.append(
                        {
                            "model": model,
                            "lead_day": int(day),
                            "layer": layer,
                            "k": k_value,
                            "q_coherence": float(coherence[day_index, layer_index, k_value]),
                            "q_power_ratio": float(power_ratio[day_index, layer_index, k_value]),
                            "q_error_power_ratio": float(error_ratio[day_index, layer_index, k_value]),
                            "eke_ratio": float(eke_ratio[day_index, layer_index, k_value]),
                        }
                    )

        q_full = metric_arrays[("q", "full")]
        joint = (q_full[:, :, 0, 1] < 0.6) & (q_full[:, :, 0, 0] > 1.0)
        horizons = [
            sustained_first_day(row, args.consecutive_days) for row in joint
        ]
        broken = [(day, case) for case, day in enumerate(horizons) if day is not None]
        if broken:
            selected_day, selected_case = min(broken)
        else:
            final_errors = q_full[:, -1, 0, 0]
            if np.isfinite(final_errors).any():
                selected_case = int(np.nanargmax(final_errors))
                selected_day = lead_days
            else:
                finite_errors = np.where(
                    np.isfinite(q_full[:, :, 0, 0]),
                    q_full[:, :, 0, 0],
                    -np.inf,
                )
                selected_case, selected_day = np.unravel_index(
                    int(np.argmax(finite_errors)), finite_errors.shape
                )
        worst_case_selections[model] = (selected_case, selected_day)

    daily = pd.DataFrame(daily_rows)
    breaks = pd.DataFrame(break_rows)
    wavenumber = pd.DataFrame(wavenumber_rows)
    physical = pd.DataFrame(physical_rows)
    probabilistic = pd.DataFrame(probabilistic_rows)
    break_summary = summarize_breaks(breaks)

    daily.to_csv(csv_dir / "daily_skill.csv", index=False)
    breaks.to_csv(csv_dir / "break_horizons_by_case.csv", index=False)
    break_summary.to_csv(csv_dir / "model_break_summary.csv", index=False)
    wavenumber.to_csv(csv_dir / "wavenumber_skill.csv", index=False)
    physical.to_csv(csv_dir / "physical_diagnostics.csv", index=False)
    probabilistic.to_csv(csv_dir / "probabilistic_skill.csv", index=False)

    plot_daily_skill(daily, figure_dir / "01_weather_skill_vs_lead.png")
    plot_break_horizons(
        breaks, lead_days, figure_dir / "02_break_horizon_distribution.png"
    )
    plot_wavenumber_heatmaps(
        wavenumber, lead_days, figure_dir / "03_wavenumber_coherence.png"
    )
    plot_physical_drift(
        physical, figure_dir / "04_physical_drift.png"
    )
    plot_worst_cases(
        worst_case_selections,
        forecast_root,
        reference_h,
        figure_dir / "05_worst_case_snapshots.png",
    )
    plot_probabilistic_skill(
        probabilistic, figure_dir / "06_probabilistic_skill.png"
    )
    write_summary(
        output / "failure_atlas_summary.md",
        daily,
        break_summary,
        physical,
        lead_days,
    )

    evaluation_manifest = {
        "evaluation": "qg_failure_atlas",
        "forecast_manifest": str(manifest_path),
        "data_dir": str(args.data_dir.resolve()),
        "output_dir": str(output),
        "models": models,
        "model_labels": MODEL_LABELS,
        "model_member_counts": member_counts,
        "n_cases": n_cases,
        "lead_days": lead_days,
        "weather_break_definition": (
            f"first of {args.consecutive_days} consecutive daily outputs with "
            "pattern correlation < 0.6 and climatology-normalized RMSE > 1"
        ),
        "fields": ["potential vorticity", "streamfunction", "velocity"],
        "bands": {
            "low": "radial k <= 1/3 one-dimensional Nyquist",
            "middle": "1/3 < radial k <= 2/3 one-dimensional Nyquist",
            "high": "radial k > 2/3 one-dimensional Nyquist, including corners",
        },
        "normalizations": {
            f"{field}_{band}": values.tolist()
            for (field, band), values in normalizations.items()
        },
        "worst_case_selections": {
            model: {"case": case, "lead_day": day}
            for model, (case, day) in worst_case_selections.items()
        },
        "interpretation": (
            "Weather metrics assess the ensemble-mean event trajectory before "
            "phase decorrelation. Energy, PV-variance, and spectral power ratios "
            "use member-level quantities averaged within each forecast case. "
            "The probabilistic score is the fair finite-ensemble energy score."
        ),
        "censoring": (
            "Cases without a joint break by the final lead are right-censored; "
            "the survival figure retains them in the at-risk population."
        ),
    }
    (output / "failure_atlas_manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2) + "\n"
    )
    print(f"Failure atlas complete: {output}")


if __name__ == "__main__":
    main()
