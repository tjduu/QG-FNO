"""Render 90-day upper-layer PV animations from saved forecasts and reference data."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


MODELS = ("no_closure", "standard_fno")
TITLES = ("Coarse QG", "Coarse QG + Standard FNO")
FILENAMES = ("coarse.gif", "coarse_fno.gif")
ERROR_TITLES = ("Coarse QG vs. Reference", "Standard FNO vs. Reference")
ERROR_FILENAMES = ("coarse_error.gif", "coarse_fno_error.gif")
LEAD_DAYS = 90
GRID_SIZE = 64
SPECTRAL_SHAPE = (2, GRID_SIZE, GRID_SIZE // 2 + 1)
MAP_SIZE = 256
MARGIN = 16
MAP_TOP = 54
BACKGROUND, INK, MUTED = 240, 241, 242
COLORS = np.array([(33, 85, 153), (245, 245, 237), (166, 33, 49)])


def load_pair(atlas, case):
    manifest = json.loads((atlas / "forecast_manifest.json").read_text())
    if manifest["lead_days"] != LEAD_DAYS or manifest["checkpoint"] != 360:
        raise ValueError("Expected a 90-day atlas using the 360-step checkpoint.")
    indices = manifest["initial_condition_indices"]
    if not 0 <= case < len(indices):
        raise ValueError(f"Case must be between 0 and {len(indices) - 1}.")

    fields = []
    initial_states = []
    expected_shape = (1, LEAD_DAYS + 1, *SPECTRAL_SHAPE)
    for model in MODELS:
        path = atlas / "forecasts" / model / f"qh_{case}.npy"
        forecast = np.load(path, mmap_mode="r", allow_pickle=False)
        if forecast.shape != expected_shape or not np.iscomplexobj(forecast):
            raise ValueError(f"Expected a deterministic spectral array {expected_shape}: {path}")
        if not np.isfinite(forecast).all():
            raise ValueError(f"Nonfinite forecast: {path}")
        initial_states.append(forecast[0, 0].copy())
        fields.append(upper_layer_pv(forecast[0]))
    if not np.array_equal(*initial_states):
        raise ValueError("The two forecasts have different day-zero states.")
    return fields, indices[case], manifest["steps_per_day"], initial_states[0]


def upper_layer_pv(spectral):
    return np.fft.irfft2(spectral[:, 0], s=(GRID_SIZE, GRID_SIZE), axes=(-2, -1))


def load_reference(data_dir, initial_index, steps_per_day, initial_state):
    # Use the same coarse spectral filter as forecast verification.
    from qg_closure.core.model import Model
    from qg_closure.utils import coarsen_model

    data_root = data_dir / "nx1024"
    validation = np.load(data_root / "validation_data.npy", mmap_mode="r", allow_pickle=False)
    days = initial_index + np.arange(LEAD_DAYS + 1) * steps_per_day
    if validation.ndim != 4 or validation.shape[1:] != SPECTRAL_SHAPE:
        raise ValueError(f"Expected coarse spectral validation snapshots shaped {SPECTRAL_SHAPE}.")
    if not np.iscomplexobj(validation) or days[0] < 0 or days[-1] >= len(validation):
        raise ValueError("Validation data must contain the requested 90 days of spectral PV.")

    fine = Model.load(str(data_root / "m.pkl"))
    coarse = coarsen_model(fine, factor=fine.grid.n_x // GRID_SIZE)
    spectral_filter = np.asarray(coarse.mechanisms["spectral_filter"].exp_filter)
    reference = np.asarray(validation[days], dtype=initial_state.dtype)
    reference *= spectral_filter
    if not np.isfinite(reference).all():
        raise ValueError("Reference trajectory contains nonfinite values.")
    if not np.allclose(reference[0], initial_state, rtol=1e-5, atol=1e-11):
        raise ValueError("Reference day zero does not match the forecasts. Check --data-dir.")
    return upper_layer_pv(reference)


def color_palette():
    anchors = [0, 119.5, 239]
    ramp = np.column_stack(
        [np.interp(np.arange(240), anchors, COLORS[:, channel]) for channel in range(3)]
    ).round().astype(np.uint8)
    ui = [(250, 251, 253), (24, 35, 50), (76, 92, 112)]
    return [*ramp.ravel().tolist(), *(channel for color in ui for channel in color), *([0] * 39)]


def render_gif(path, field, title, limit, case, *, difference=False):
    palette = color_palette()
    title_font = ImageFont.load_default(size=17)
    label_font = ImageFont.load_default(size=12)
    width = MAP_SIZE + 2 * MARGIN
    template = Image.new("P", (width, MAP_TOP + MAP_SIZE + 58), BACKGROUND)
    template.putpalette(palette)
    draw = ImageDraw.Draw(template)
    draw.text((MARGIN, 10), title, fill=INK, font=title_font)
    subtitle = "Upper-layer PV error" if difference else "Upper-layer PV"
    draw.text((MARGIN, 34), f"{subtitle}  |  Case {case}", fill=MUTED, font=label_font)

    bar_y = MAP_TOP + MAP_SIZE + 10
    bar_left = (width - MAP_SIZE) // 2
    for x in range(MAP_SIZE):
        color = round(239 * x / (MAP_SIZE - 1))
        draw.line((bar_left + x, bar_y, bar_left + x, bar_y + 7), fill=color)
    draw.text((bar_left, bar_y + 15), f"{-limit:.2e}", fill=MUTED, font=label_font)
    draw.text((width // 2, bar_y + 15), "0", fill=MUTED, font=label_font, anchor="mt")
    draw.text((bar_left + MAP_SIZE, bar_y + 15), f"{limit:.2e}", fill=MUTED, font=label_font, anchor="rt")
    quantity = "Forecast minus reference (s^-1)" if difference else "PV anomaly (s^-1)"
    draw.text((width // 2, bar_y + 31), quantity, fill=MUTED, font=label_font, anchor="mt")

    frames = []
    for day, pv in enumerate(field):
        frame = template.copy()
        scaled = np.rint(119.5 * (1 + np.clip(pv[::-1] / limit, -1, 1))).astype(np.uint8)
        # Interpolate once, then double display pixels to keep GIFs compact.
        panel = Image.fromarray(scaled).resize((128, 128), Image.Resampling.BILINEAR)
        panel = panel.resize((MAP_SIZE, MAP_SIZE), Image.Resampling.NEAREST)
        frame.paste(panel, (MARGIN, MAP_TOP))
        ImageDraw.Draw(frame).text(
            (width - MARGIN, 34), f"Day {day:02d} / {LEAD_DAYS}",
            fill=INK, font=label_font, anchor="rt",
        )
        frames.append(frame)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], loop=0,
        duration=100, optimize=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True, help="Completed deterministic failure atlas")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the GIFs")
    parser.add_argument("--case", type=int, default=1, help="Zero-based atlas case index (default: 1)")
    parser.add_argument("--data-dir", type=Path, help="Data root containing nx1024/ for the two error GIFs")
    args = parser.parse_args()

    fields, initial_index, steps_per_day, initial_state = load_pair(args.atlas_dir, args.case)
    reference = None
    if args.data_dir is not None:
        reference = load_reference(args.data_dir, initial_index, steps_per_day, initial_state)
    pv_limit = float(np.percentile(np.abs(fields), 99))
    if not np.isfinite(pv_limit) or pv_limit <= 0:
        raise ValueError("Could not determine a positive shared colour scale.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Atlas case {args.case}, validation index {initial_index}, shared PV limit ±{pv_limit:.3e} s^-1")
    for filename, title, field in zip(FILENAMES, TITLES, fields):
        path = args.output_dir / filename
        render_gif(path, field, title, pv_limit, args.case)
        print(f"{path} ({path.stat().st_size / 1024**2:.2f} MiB)")
    if reference is not None:
        errors = [field - reference for field in fields]
        magnitudes = np.abs(errors)
        error_limit = float(np.percentile(magnitudes, 99))
        if error_limit == 0:
            error_limit = float(magnitudes.max()) or pv_limit
        print(f"Shared PV error limit ±{error_limit:.3e} s^-1")
        for filename, title, error in zip(ERROR_FILENAMES, ERROR_TITLES, errors):
            path = args.output_dir / filename
            render_gif(path, error, title, error_limit, args.case, difference=True)
            print(f"{path} ({path.stat().st_size / 1024**2:.2f} MiB)")


if __name__ == "__main__":
    main()
