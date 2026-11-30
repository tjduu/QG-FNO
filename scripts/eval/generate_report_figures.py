"""Create the five report figures from completed QG evaluation tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "no_closure": "No closure",
    "cnn": "Deterministic CNN",
    "standard_fno": "Standard FNO",
    "m28w7_fno": "FNO m28w7",
    "local_fno": "Local FNO",
    "stochastic_cnn": "Stochastic CNN",
    "stochastic_fno_fp32": "Stochastic FNO FP32",
    "deterministic_cnn_ensemble": "Deterministic CNN + input noise",
    "deterministic_fno_fp32_ensemble": "Deterministic FNO FP32 + input noise",
}

MODEL_COLOURS = {
    "no_closure": "#777777",
    "cnn": "#0072B2",
    "standard_fno": "#D55E00",
    "m28w7_fno": "#CC79A7",
    "local_fno": "#009E73",
    "stochastic_cnn": "#56B4E9",
    "stochastic_fno_fp32": "#E69F00",
    "deterministic_cnn_ensemble": "#6A3D9A",
    "deterministic_fno_fp32_ensemble": "#8C564B",
}

LINE_STYLES = {
    "no_closure": (0, (3, 2)),
    "cnn": "-",
    "standard_fno": "-",
    "m28w7_fno": "-",
    "local_fno": "-",
    "stochastic_cnn": "-",
    "stochastic_fno_fp32": "-",
    "deterministic_cnn_ensemble": (0, (5, 2)),
    "deterministic_fno_fp32_ensemble": (0, (5, 2)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate five report figures from completed QG evaluations."
    )
    parser.add_argument("--deterministic-atlas", type=Path, required=True)
    parser.add_argument("--matched-atlas", type=Path, required=True)
    parser.add_argument("--weather-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.7,
            "lines.linewidth": 1.6,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_table(root: Path, name: str, required: set[str]) -> pd.DataFrame:
    path = root / "csv" / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation table: {path}")
    table = pd.read_csv(path)
    missing = required.difference(table.columns)
    if missing:
        raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
    return table


def read_manifest(root: Path, name: str) -> dict:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation manifest: {path}")
    return json.loads(path.read_text())


def require_models(table: pd.DataFrame, models: list[str], source: str) -> None:
    available = set(table["model"].unique())
    missing = set(models).difference(available)
    if missing:
        raise RuntimeError(f"{source} is missing models: {sorted(missing)}")


def verify_inputs(
    deterministic_root: Path,
    matched_root: Path,
    weather_root: Path,
) -> tuple[dict, dict, dict]:
    deterministic = read_manifest(deterministic_root, "forecast_manifest.json")
    matched = read_manifest(matched_root, "forecast_manifest.json")
    weather = read_manifest(weather_root, "evaluation_manifest.json")

    if deterministic.get("initial_condition_indices") != matched.get(
        "initial_condition_indices"
    ):
        raise RuntimeError(
            "The deterministic and matched atlases use different initial states"
        )
    for manifest, label in ((deterministic, "deterministic"), (matched, "matched")):
        if manifest.get("lead_days") != 90 or manifest.get("n_cases") != 50:
            raise RuntimeError(f"The {label} atlas is not the expected 50-case 90-day run")
        if manifest.get("checkpoint") != 360:
            raise RuntimeError(f"The {label} atlas does not use checkpoint l360")

    noise = matched.get("deterministic_ensemble_inference", {})
    if not noise.get("enabled") or noise.get("output_noise_added") is not False:
        raise RuntimeError("Matched atlas does not describe input-noise-only inference")
    if noise.get("input_noise_std_standardized_pv") != 1.0:
        raise RuntimeError("Matched atlas does not use unit standard-normal PV noise")
    if noise.get("members") != 20:
        raise RuntimeError("Matched atlas does not use 20 deterministic members")
    if weather.get("forecast_steps") != 360 or weather.get("n_cases") != 50:
        raise RuntimeError("Weather evaluation is not the expected 50-case 30-day run")
    return deterministic, matched, weather


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
    )


def add_lead_markers(ax: plt.Axes, *, threshold: float | None = None) -> None:
    ax.axvline(30, color="#555555", linewidth=0.8, linestyle=(0, (2, 2)), alpha=0.7)
    if threshold is not None:
        ax.axhline(
            threshold,
            color="#222222",
            linewidth=0.9,
            linestyle=(0, (4, 2)),
            alpha=0.8,
        )
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 30, 60, 90])
    ax.grid(axis="both", color="#D9D9D9", linewidth=0.5, alpha=0.65)


def plot_skill_curve(
    ax: plt.Axes,
    table: pd.DataFrame,
    models: list[str],
    *,
    layer: str,
    metric: str,
) -> None:
    subset = table[
        (table["field"] == "q")
        & (table["band"] == "high")
        & (table["layer"] == layer)
        & (table["metric"] == metric)
    ]
    for model in models:
        values = subset[subset["model"] == model].sort_values("lead_day")
        if values.empty:
            raise RuntimeError(f"Missing {layer} high-band {metric} for {model}")
        ax.plot(
            values["lead_day"],
            values["median"],
            color=MODEL_COLOURS[model],
            linestyle=LINE_STYLES[model],
            label=MODEL_LABELS[model],
        )
        ax.fill_between(
            values["lead_day"].to_numpy(),
            values["p05"].to_numpy(),
            values["p95"].to_numpy(),
            color=MODEL_COLOURS[model],
            alpha=0.08,
            linewidth=0,
        )


def plot_break_bars(
    ax: plt.Axes,
    summary: pd.DataFrame,
    models: list[str],
    *,
    layer: str,
) -> None:
    subset = summary[
        (summary["field"] == "q")
        & (summary["band"] == "high")
        & (summary["layer"] == layer)
    ].set_index("model")
    fractions = [float(subset.loc[model, "fraction_broken_by_end"]) for model in models]
    counts = [int(subset.loc[model, "cases_broken"]) for model in models]
    x = np.arange(len(models))
    ax.bar(x, fractions, color=[MODEL_COLOURS[model] for model in models], width=0.72)
    for position, fraction, count in zip(x, fractions, counts):
        ax.text(position, fraction + 0.025, f"{count}/50", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, [MODEL_LABELS[model].replace("Deterministic ", "") for model in models])
    ax.tick_params(axis="x", rotation=32)
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Fraction broken by day 90")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.65)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_1(
    daily: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    models = ["no_closure", "cnn", "standard_fno", "m28w7_fno", "local_fno"]
    require_models(daily, models, "deterministic daily skill")
    require_models(summary, models, "deterministic break summary")

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3))
    for row, layer in enumerate(("upper", "lower")):
        plot_skill_curve(axes[row, 0], daily, models, layer=layer, metric="correlation")
        plot_skill_curve(axes[row, 1], daily, models, layer=layer, metric="nrmse")
        add_lead_markers(axes[row, 0], threshold=0.6)
        add_lead_markers(axes[row, 1], threshold=1.0)
        axes[row, 0].set_ylim(-0.05, 1.03)
        axes[row, 0].set_ylabel(f"{layer.capitalize()} PV correlation")
        axes[row, 1].set_ylabel(f"{layer.capitalize()} PV normalized RMSE")
        plot_break_bars(axes[row, 2], summary, models, layer=layer)
        axes[row, 2].set_title(f"{layer.capitalize()}-layer breaks")

    axes[0, 0].set_title("High-band pattern correlation")
    axes[0, 1].set_title("High-band error")
    for ax in axes[1, :2]:
        ax.set_xlabel("Forecast lead (days)")
    for ax in axes[0, :2]:
        ax.tick_params(labelbottom=False)
    for index, ax in enumerate(axes.flat):
        panel_label(ax, chr(ord("a") + index))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=1.2, h_pad=1.25)
    save_figure(fig, output_dir, "Figure_1_deterministic_skill_and_breaks")

    daily[
        (daily["model"].isin(models))
        & (daily["field"] == "q")
        & (daily["band"] == "high")
        & (daily["metric"].isin(["correlation", "nrmse"]))
    ].to_csv(data_dir / "Figure_1_daily_skill.csv", index=False)
    summary[
        (summary["model"].isin(models))
        & (summary["field"] == "q")
        & (summary["band"] == "high")
    ].to_csv(data_dir / "Figure_1_break_summary.csv", index=False)


def combined_wavenumber_table(
    deterministic: pd.DataFrame,
    matched: pd.DataFrame,
) -> pd.DataFrame:
    deterministic_models = ["cnn", "standard_fno"]
    stochastic_models = ["stochastic_cnn", "stochastic_fno_fp32"]
    require_models(deterministic, deterministic_models, "deterministic wavenumber skill")
    require_models(matched, stochastic_models, "matched wavenumber skill")
    return pd.concat(
        (
            deterministic[deterministic["model"].isin(deterministic_models)],
            matched[matched["model"].isin(stochastic_models)],
        ),
        ignore_index=True,
    )


def figure_2(
    deterministic: pd.DataFrame,
    matched: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    table = combined_wavenumber_table(deterministic, matched)
    models = ["cnn", "standard_fno", "stochastic_cnn", "stochastic_fno_fp32"]
    table = table[
        (table["layer"] == "upper")
        & (table["lead_day"].isin([30, 90]))
        & (table["k"].between(1, 32))
    ].copy()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for column, day in enumerate((30, 90)):
        subset = table[table["lead_day"] == day]
        for model in models:
            values = subset[subset["model"] == model].sort_values("k")
            axes[0, column].plot(
                values["k"], values["q_coherence"],
                color=MODEL_COLOURS[model], linestyle=LINE_STYLES[model],
                label=MODEL_LABELS[model],
            )
            axes[1, column].plot(
                values["k"], values["q_power_ratio"],
                color=MODEL_COLOURS[model], linestyle=LINE_STYLES[model],
            )
        axes[0, column].set_title(f"Day {day}")
        axes[0, column].set_ylim(-0.03, 1.03)
        axes[1, column].set_yscale("log")
        axes[1, column].set_ylim(1e-3, 1e4)
        for row in range(2):
            axes[row, column].axvspan(64 / 3, 32, color="#BDBDBD", alpha=0.13, linewidth=0)
            axes[row, column].axvline(64 / 3, color="#777777", linewidth=0.7, linestyle=(0, (2, 2)))
            axes[row, column].grid(axis="both", color="#D9D9D9", linewidth=0.5, alpha=0.65)
            axes[row, column].set_xlim(1, 32)
            axes[row, column].set_xticks([1, 8, 16, 24, 32])
        axes[1, column].axhline(1.0, color="#222222", linewidth=0.9, linestyle=(0, (4, 2)))
        axes[1, column].set_xlabel("Radial wavenumber $k$")

    axes[0, 0].set_ylabel("Upper-layer PV coherence")
    axes[1, 0].set_ylabel("Upper-layer PV power ratio")
    axes[0, 0].text(0.69, 0.08, "smaller resolved scales", transform=axes[0, 0].transAxes, fontsize=7.2, color="#555555")
    for index, ax in enumerate(axes.flat):
        panel_label(ax, chr(ord("a") + index))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=1.6, h_pad=1.4)
    save_figure(fig, output_dir, "Figure_2_upper_layer_scale_dependence")
    table.to_csv(data_dir / "Figure_2_wavenumber_skill.csv", index=False)


def combined_physical_table(
    deterministic: pd.DataFrame,
    matched: pd.DataFrame,
) -> pd.DataFrame:
    deterministic_models = ["no_closure", "cnn", "standard_fno"]
    stochastic_models = ["stochastic_cnn", "stochastic_fno_fp32"]
    require_models(deterministic, deterministic_models, "deterministic physical diagnostics")
    require_models(matched, stochastic_models, "matched physical diagnostics")
    return pd.concat(
        (
            deterministic[deterministic["model"].isin(deterministic_models)],
            matched[matched["model"].isin(stochastic_models)],
        ),
        ignore_index=True,
    )


def figure_3(
    deterministic: pd.DataFrame,
    matched: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    table = combined_physical_table(deterministic, matched)
    models = ["no_closure", "cnn", "standard_fno", "stochastic_cnn", "stochastic_fno_fp32"]
    metrics = [
        ("height_weighted_eke_ratio", "Total EKE"),
        ("near_cutoff_eke_fraction_ratio", "Near-cutoff EKE share"),
        ("upper_pv_variance_ratio", "Upper-layer PV variance"),
        ("lower_pv_variance_ratio", "Lower-layer PV variance"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for index, (metric, title) in enumerate(metrics):
        ax = axes.flat[index]
        values = table[table["metric"] == metric]
        for model in models:
            rows = values[values["model"] == model].sort_values("lead_day")
            median = np.log10(np.clip(rows["median"].to_numpy(), 1e-12, None))
            lower = np.log10(np.clip(rows["p05"].to_numpy(), 1e-12, None))
            upper = np.log10(np.clip(rows["p95"].to_numpy(), 1e-12, None))
            ax.plot(
                rows["lead_day"], median,
                color=MODEL_COLOURS[model], linestyle=LINE_STYLES[model],
                label=MODEL_LABELS[model],
            )
            ax.fill_between(
                rows["lead_day"].to_numpy(), lower, upper,
                color=MODEL_COLOURS[model], alpha=0.07, linewidth=0,
            )
        ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle=(0, (4, 2)))
        add_lead_markers(ax)
        ax.set_title(title)
        ax.set_ylabel(r"$\log_{10}$(forecast/reference)")
        panel_label(ax, chr(ord("a") + index))
    for ax in axes[1]:
        ax.set_xlabel("Forecast lead (days)")
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=1.4, h_pad=1.3)
    save_figure(fig, output_dir, "Figure_3_physical_drift")
    table.to_csv(data_dir / "Figure_3_physical_diagnostics.csv", index=False)


def figure_4(
    probabilistic: pd.DataFrame,
    breaks: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    models = ["stochastic_cnn", "stochastic_fno_fp32"]
    require_models(probabilistic, models, "matched probabilistic skill")
    require_models(breaks, models, "matched break summary")
    full = probabilistic[
        (probabilistic["model"].isin(models)) & (probabilistic["band"] == "full")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for index, (metric, title, ylabel) in enumerate(
        (
            ("score", "Energy score", "Normalized score"),
            ("accuracy", "Member-to-reference distance", "Normalized distance"),
            ("dispersion", "Member-pair dispersion reward", "Normalized dispersion"),
        )
    ):
        ax = axes.flat[index]
        for model in models:
            rows = full[(full["model"] == model) & (full["metric"] == metric)].sort_values("lead_day")
            ax.plot(rows["lead_day"], rows["mean"], color=MODEL_COLOURS[model], label=MODEL_LABELS[model])
            ax.fill_between(
                rows["lead_day"].to_numpy(), rows["p05"].to_numpy(), rows["p95"].to_numpy(),
                color=MODEL_COLOURS[model], alpha=0.10, linewidth=0,
            )
        add_lead_markers(ax)
        ax.set_title(title)
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel(ylabel)
        panel_label(ax, chr(ord("a") + index))

    ax = axes[1, 1]
    values = breaks[
        (breaks["model"].isin(models))
        & (breaks["field"] == "q")
        & (breaks["band"] == "high")
        & (breaks["layer"] == "upper")
    ].set_index("model")
    fractions = [float(values.loc[model, "fraction_broken_by_end"]) for model in models]
    counts = [int(values.loc[model, "cases_broken"]) for model in models]
    x = np.arange(2)
    ax.bar(x, fractions, color=[MODEL_COLOURS[model] for model in models], width=0.62)
    for position, fraction, count in zip(x, fractions, counts):
        ax.text(position, fraction + 0.025, f"{count}/50", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, ["CNN", "FNO FP32"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction broken by day 90")
    ax.set_title("Upper-layer high-band weather breaks")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.65)
    panel_label(ax, "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5, h_pad=1.35)
    save_figure(fig, output_dir, "Figure_4_stochastic_score_decomposition")
    full.to_csv(data_dir / "Figure_4_probabilistic_skill.csv", index=False)
    values.reset_index().to_csv(data_dir / "Figure_4_break_summary.csv", index=False)


def curve_from_daily(table: pd.DataFrame, model: str) -> pd.DataFrame:
    return table[
        (table["model"] == model)
        & (table["field"] == "q")
        & (table["band"] == "high")
        & (table["layer"] == "upper")
        & (table["metric"] == "correlation")
    ].sort_values("lead_day")


def figure_5(
    deterministic_daily: pd.DataFrame,
    matched_daily: pd.DataFrame,
    deterministic_breaks: pd.DataFrame,
    matched_breaks: pd.DataFrame,
    weather_comparison: pd.DataFrame,
    matched_probabilistic: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))

    architecture_models = {
        "CNN": ["cnn", "deterministic_cnn_ensemble", "stochastic_cnn"],
        "FNO": ["standard_fno", "deterministic_fno_fp32_ensemble", "stochastic_fno_fp32"],
    }
    for column, (architecture, models) in enumerate(architecture_models.items()):
        ax = axes[0, column]
        for model in models:
            source = deterministic_daily if model in {"cnn", "standard_fno"} else matched_daily
            rows = curve_from_daily(source, model)
            if rows.empty:
                raise RuntimeError(f"Missing upper high-band correlation for {model}")
            ax.plot(
                rows["lead_day"], rows["median"],
                color=MODEL_COLOURS[model], linestyle=LINE_STYLES[model],
                label=MODEL_LABELS[model],
            )
            ax.fill_between(
                rows["lead_day"].to_numpy(), rows["p05"].to_numpy(), rows["p95"].to_numpy(),
                color=MODEL_COLOURS[model], alpha=0.08, linewidth=0,
            )
        add_lead_markers(ax, threshold=0.6)
        ax.set_ylim(-0.05, 1.03)
        ax.set_title(f"{architecture}: upper-layer high-band correlation")
        ax.set_xlabel("Forecast lead (days)")
        ax.set_ylabel("PV pattern correlation")
        ax.legend(frameon=False, loc="lower left")
        panel_label(ax, chr(ord("a") + column))

    ax = axes[1, 0]
    old = weather_comparison[
        (weather_comparison["band"] == "full") & (weather_comparison["lead_day"] == 30)
    ]
    if len(old) != 1:
        raise RuntimeError("Expected one day-30 full-field weather-comparison row")
    old = old.iloc[0]
    matched_scores = matched_probabilistic[
        (matched_probabilistic["band"] == "full")
        & (matched_probabilistic["lead_day"] == 30)
        & (matched_probabilistic["metric"] == "score")
    ].set_index("model")
    score_labels = ["Original\ndeterministic", "Input-noise\ndeterministic", "Trained\nstochastic"]
    scores = [
        float(old["deterministic_mean_score"]),
        float(matched_scores.loc["deterministic_cnn_ensemble", "mean"]),
        float(matched_scores.loc["stochastic_cnn", "mean"]),
    ]
    score_colours = [MODEL_COLOURS["cnn"], MODEL_COLOURS["deterministic_cnn_ensemble"], MODEL_COLOURS["stochastic_cnn"]]
    x = np.arange(3)
    ax.bar(x, scores, color=score_colours, width=0.68)
    ax.set_yscale("log")
    ax.set_xticks(x, score_labels)
    ax.set_ylabel("Day-30 full-field score")
    ax.set_title("CNN inference comparisons")
    for position, score, cases in zip(x, scores, (25, 49, 50)):
        ax.text(position, score * 1.14, f"{score:.3f}\n$n={cases}$", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0.07, 12)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.65, which="both")
    panel_label(ax, "c")

    ax = axes[1, 1]
    configurations = ["Original", "Input noise", "Stochastic"]
    cnn_models = ["cnn", "deterministic_cnn_ensemble", "stochastic_cnn"]
    fno_models = ["standard_fno", "deterministic_fno_fp32_ensemble", "stochastic_fno_fp32"]

    def break_fraction(model: str) -> float:
        source = deterministic_breaks if model in {"cnn", "standard_fno"} else matched_breaks
        row = source[
            (source["model"] == model)
            & (source["field"] == "q")
            & (source["band"] == "high")
            & (source["layer"] == "upper")
        ]
        if len(row) != 1:
            raise RuntimeError(f"Expected one upper high-band break row for {model}")
        return float(row.iloc[0]["fraction_broken_by_end"])

    cnn_fractions = [break_fraction(model) for model in cnn_models]
    fno_fractions = [break_fraction(model) for model in fno_models]
    x = np.arange(3)
    width = 0.34
    ax.bar(x - width / 2, cnn_fractions, width, color="#0072B2", label="CNN")
    ax.bar(x + width / 2, fno_fractions, width, color="#D55E00", label="FNO")
    for positions, values in ((x - width / 2, cnn_fractions), (x + width / 2, fno_fractions)):
        for position, value in zip(positions, values):
            ax.text(position, value + 0.025, f"{round(50 * value):.0f}/50", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, configurations)
    # Leave a clean header band for the two-colour key and the 50/50 labels.
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Fraction broken by day 90")
    ax.set_title("Upper-layer high-band breaks")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.65)
    panel_label(ax, "d")

    fig.tight_layout(w_pad=1.5, h_pad=1.45)
    save_figure(fig, output_dir, "Figure_5_inference_setup_comparison")

    curve_data = []
    for models in architecture_models.values():
        for model in models:
            source = deterministic_daily if model in {"cnn", "standard_fno"} else matched_daily
            curve_data.append(curve_from_daily(source, model))
    pd.concat(curve_data, ignore_index=True).to_csv(data_dir / "Figure_5_daily_skill.csv", index=False)
    pd.DataFrame(
        {
            "configuration": score_labels,
            "score": scores,
            "cases": [25, 49, 50],
        }
    ).to_csv(data_dir / "Figure_5_cnn_day30_scores.csv", index=False)
    pd.DataFrame(
        {
            "configuration": configurations,
            "cnn_fraction_broken": cnn_fractions,
            "fno_fraction_broken": fno_fractions,
            "cnn_model": cnn_models,
            "fno_model": fno_models,
        }
    ).to_csv(data_dir / "Figure_5_break_fractions.csv", index=False)


def write_readme(output_dir: Path, manifests: tuple[dict, dict, dict]) -> None:
    deterministic, matched, weather = manifests
    text = f"""# Five report figures

Generated from the recorded QG evaluations.

- Deterministic atlas commit: `{deterministic.get('git_commit', 'unknown')}`
- Matched ensemble atlas commit: `{matched.get('git_commit', 'unknown')}`
- Deterministic and matched atlases: 50 cases, checkpoint `l360`, 90-day lead
- Focused weather evaluation: {weather.get('n_cases', 'unknown')} cases, 30-day lead

Each numbered figure is saved as a vector PDF and a 300-dpi PNG. The exact rows
used to draw each panel are stored in `figure_data/`.

## Figure 1. Deterministic skill and weather breaks

High-wavenumber PV pattern correlation, normalized RMSE, and the fraction of
cases crossing the joint weather-break threshold in each layer. Ribbons show
the 5th--95th percentile range across cases. The vertical line marks the
30-day training horizon. The horizontal lines mark the break thresholds.

## Figure 2. Upper-layer scale dependence

Upper-layer PV Fourier coherence and forecast-to-reference power ratio at days
30 and 90. The shaded range marks the smaller resolved scales used by the high
band. Radial modes above the one-dimensional Nyquist wavenumber are excluded
because the number of represented Fourier coefficients changes sharply there.

## Figure 3. Physical drift

Median physical-statistic ratios for the original deterministic CNN and
standard FNO, the trained stochastic CNN and FP32 FNO, and the no-closure
control. A value of zero on the plotted log scale means exact agreement with
the reference. Ribbons show the 5th--95th percentile range across cases.

## Figure 4. Stochastic score decomposition

Full-field energy score, member-to-reference distance, member-pair dispersion
reward, and upper-layer high-band weather breaks for the two trained
20-member stochastic ensembles. Lower energy score is better. Dispersion is a
reward subtracted from the member-to-reference term and should be interpreted
together with both accuracy and the final score.

## Figure 5. Inference setup comparison

Upper-layer high-band skill compares the original deterministic forecasts,
noise-added deterministic ensembles, and trained stochastic ensembles. The
day-30 CNN score panel places the original 25-case held-out result beside the
49-finite-case noisy ensemble and the 50-case stochastic ensemble. These bars
summarize different case aggregations and are descriptive rather than a paired
effect estimate. The original FNO curve is the standard FNO, whereas the
noise-added and stochastic FNO curves use the width-24 FP32 architecture. An
unperturbed width-24 FP32 90-day atlas is not available, so the FNO lines do
not form a before-and-after pair.
"""
    (output_dir / "README.md").write_text(text)


def main() -> None:
    args = parse_args()
    configure_style()
    deterministic_root = args.deterministic_atlas.resolve()
    matched_root = args.matched_atlas.resolve()
    weather_root = args.weather_evaluation.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "figure_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    manifests = verify_inputs(deterministic_root, matched_root, weather_root)

    daily_required = {
        "model", "field", "band", "layer", "lead_day", "metric",
        "median", "p05", "p95",
    }
    break_required = {
        "model", "field", "band", "layer", "cases_broken",
        "fraction_broken_by_end", "numerical_failures",
    }
    wave_required = {
        "model", "lead_day", "layer", "k", "q_coherence", "q_power_ratio",
    }
    physical_required = {
        "model", "lead_day", "metric", "median", "p05", "p95",
    }
    probabilistic_required = {
        "model", "band", "lead_day", "metric", "mean", "p05", "p95",
        "finite_cases", "ensemble_members",
    }

    deterministic_daily = read_table(deterministic_root, "daily_skill.csv", daily_required)
    deterministic_breaks = read_table(deterministic_root, "model_break_summary.csv", break_required)
    deterministic_wave = read_table(deterministic_root, "wavenumber_skill.csv", wave_required)
    deterministic_physical = read_table(deterministic_root, "physical_diagnostics.csv", physical_required)

    matched_daily = read_table(matched_root, "daily_skill.csv", daily_required)
    matched_breaks = read_table(matched_root, "model_break_summary.csv", break_required)
    matched_wave = read_table(matched_root, "wavenumber_skill.csv", wave_required)
    matched_physical = read_table(matched_root, "physical_diagnostics.csv", physical_required)
    matched_probabilistic = read_table(matched_root, "probabilistic_skill.csv", probabilistic_required)

    weather_path = weather_root / "csv" / "selected_model_comparison.csv"
    if not weather_path.is_file():
        raise FileNotFoundError(f"Missing weather comparison: {weather_path}")
    weather_comparison = pd.read_csv(weather_path)

    figure_1(deterministic_daily, deterministic_breaks, output_dir, data_dir)
    figure_2(deterministic_wave, matched_wave, output_dir, data_dir)
    figure_3(deterministic_physical, matched_physical, output_dir, data_dir)
    figure_4(matched_probabilistic, matched_breaks, output_dir, data_dir)
    figure_5(
        deterministic_daily,
        matched_daily,
        deterministic_breaks,
        matched_breaks,
        weather_comparison,
        matched_probabilistic,
        output_dir,
        data_dir,
    )
    write_readme(output_dir, manifests)
    print(f"Generated five report figures in {output_dir}")


if __name__ == "__main__":
    main()
