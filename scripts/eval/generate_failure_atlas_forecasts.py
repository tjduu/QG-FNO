"""Generate matched extended deterministic or ensemble forecasts."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
from pathlib import Path
import sys
from time import time

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate matched extended forecasts for QG closure models."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        nargs=4,
        required=True,
        metavar=("ID", "ARCH", "VARIANT", "WORKSPACE"),
        help="Repeatable model definition; ARCH is cnn or fno.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lead-days", type=int, default=90)
    parser.add_argument("--n-cases", type=int, default=50)
    parser.add_argument("--checkpoint", type=int, default=360)
    parser.add_argument("--steps-per-day", type=int, default=12)
    parser.add_argument(
        "--ensemble-members", type=int, default=20,
        help="Members generated for stochastic variants (default: 20).",
    )
    return parser.parse_args()


def parse_model_specs(raw_specs):
    """Validate CLI model definitions and prepend the no-closure control."""
    specs = [("no_closure", "none", None, None, False)]
    seen = {"no_closure"}
    for name, architecture, variant, workspace in raw_specs:
        valid_characters = "abcdefghijklmnopqrstuvwxyz0123456789_"
        if not name or any(character not in valid_characters for character in name):
            raise ValueError(
                f"Invalid model ID {name!r}; use lowercase letters, numbers, underscores"
            )
        if name in seen:
            raise ValueError(f"Duplicate or reserved model ID: {name}")
        if architecture not in {"cnn", "fno"}:
            raise ValueError(
                f"Invalid architecture {architecture!r} for {name}; use cnn or fno"
            )
        workspace_path = Path(workspace).expanduser()
        if not workspace_path.is_dir():
            raise FileNotFoundError(f"Missing workspace for {name}: {workspace_path}")
        is_stochastic = variant.startswith("stochastic")
        specs.append(
            (name, architecture, variant, workspace_path.resolve(), is_stochastic)
        )
        seen.add(name)
    return specs


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def resolve_model_dir(workspace: Path, variant: str, architecture: str, checkpoint: int):
    candidates = (workspace / "models" / variant, workspace / variant, workspace)
    filename = (
        f"nn_1_l{checkpoint}.keras"
        if architecture == "cnn" else f"model_l{checkpoint}.eqx"
    )
    for candidate in candidates:
        if (candidate / filename).is_file():
            for scaler in ("Xscaler.pkl", "Mscaler.pkl"):
                if not (candidate / scaler).is_file():
                    raise FileNotFoundError(f"Missing {candidate / scaler}")
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {filename} for {variant} below {workspace}"
    )


def validate_existing(path: Path, expected_shape, expected_dtype):
    if not path.is_file():
        return False
    try:
        values = np.load(path, mmap_mode="r")
        return values.shape == expected_shape and values.dtype == expected_dtype
    except (OSError, ValueError):
        return False


def main():
    args = parse_args()
    if (
        args.lead_days < 1 or args.n_cases < 1
        or args.steps_per_day < 1 or args.ensemble_members < 2
    ):
        raise ValueError(
            "lead days, case count, and steps per day must be positive; "
            "ensemble members must be at least two"
        )

    data_root = args.data_dir.resolve() / "nx1024"
    model_path = data_root / "m.pkl"
    validation_path = data_root / "validation_data.npy"
    if not model_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(f"Expected {model_path} and {validation_path}")

    # Check all requested checkpoints before initializing JAX or starting any run.
    model_specs = parse_model_specs(args.model)
    model_dirs = {}
    for name, architecture, variant, workspace, _is_stochastic in model_specs:
        if architecture != "none":
            model_dirs[name] = resolve_model_dir(
                workspace, variant, architecture, args.checkpoint
            )

    # Imports are local so --help does not initialize JAX/Keras.
    os.environ.setdefault("KERAS_BACKEND", "jax")
    import jax
    import jax.numpy as jnp
    import keras as k

    from qg_closure.core.model import Model
    from qg_closure.core.timesteppers import AB3
    from qg_closure.ml.nn import PeriodicPad2D
    from qg_closure.precision import COMPLEX_DTYPE, NP_COMPLEX_DTYPE, REAL_DTYPE
    from qg_closure.utils import coarsen_model, compute_m_filter

    k.config.enable_unsafe_deserialization()

    requested_devices = int(os.environ.get("QG_NUM_GPUS", "1"))
    if requested_devices < 1 or jax.local_device_count() != requested_devices:
        raise RuntimeError(
            f"QG_NUM_GPUS={requested_devices}, JAX devices={jax.local_devices()}"
        )
    devices = jax.local_devices()[:requested_devices]

    fine_model = Model.load(str(model_path))
    coarse_resolution = 64
    coarse_template = coarsen_model(
        fine_model, factor=fine_model.grid.n_x // coarse_resolution
    )
    spectral_filter = np.asarray(
        coarse_template.mechanisms["spectral_filter"].exp_filter
    )
    coarse_dt = fine_model.timestepper.dt * fine_model.grid.n_x // coarse_resolution
    lead_steps = args.lead_days * args.steps_per_day
    n_times = args.lead_days + 1
    expected_dtype = np.dtype(NP_COMPLEX_DTYPE)

    validation = np.load(validation_path, mmap_mode="r")
    required = args.n_cases * lead_steps + 1
    if validation.shape[0] < required:
        raise RuntimeError(
            f"Validation data has {validation.shape[0]} snapshots; need {required}"
        )
    initial_indices = np.arange(args.n_cases, dtype=int) * lead_steps
    initial_qh = jnp.asarray(
        np.asarray(validation[initial_indices], dtype=NP_COMPLEX_DTYPE)
        * spectral_filter,
        dtype=COMPLEX_DTYPE,
    )

    output = args.output_dir.resolve()
    forecast_root = output / "forecasts"
    forecast_root.mkdir(parents=True, exist_ok=True)
    timing_rows = []

    print(f"JAX devices: {devices}")
    print(f"Lead: {args.lead_days} days ({lead_steps} coarse steps)")
    print(f"Cases: {args.n_cases}; independent IC stride: {lead_steps} steps")
    print(f"Checkpoint: l{args.checkpoint}")

    member_counts = {
        name: args.ensemble_members if is_stochastic else 1
        for name, _architecture, _variant, _workspace, is_stochastic in model_specs
    }
    forecast_shapes = {
        name: (
            member_counts[name], n_times, 2,
            coarse_resolution, coarse_resolution // 2 + 1,
        )
        for name in member_counts
    }

    for name, architecture, variant, _workspace, is_stochastic in model_specs:
        run_dir = forecast_root / name
        run_dir.mkdir(parents=True, exist_ok=True)
        expected_shape = forecast_shapes[name]
        missing = [
            index for index in range(args.n_cases)
            if not validate_existing(
                run_dir / f"qh_{index}.npy", expected_shape, expected_dtype
            )
        ]
        if not missing:
            print(f"{name}: all {args.n_cases} forecast files already complete")
            timing_rows.append((name, 0))
            continue

        coarse = coarsen_model(
            fine_model, factor=fine_model.grid.n_x // coarse_resolution
        )
        coarse.timestepper = AB3(coarse_dt)
        nn = None
        trainable_variables = None
        non_trainable_variables = None

        if architecture != "none":
            model_dir = model_dirs[name]
            with (model_dir / "Xscaler.pkl").open("rb") as file:
                Xscaler = pickle.load(file)
            with (model_dir / "Mscaler.pkl").open("rb") as file:
                Mscaler = pickle.load(file)
            M_filter = compute_m_filter(coarse.grid, coarse_resolution)

            if architecture == "cnn":
                nn = k.saving.load_model(
                    str(model_dir / f"nn_1_l{args.checkpoint}.keras"),
                    custom_objects={"PeriodicPad2D": PeriodicPad2D},
                )
                trainable_variables = [jnp.asarray(item) for item in nn.trainable_variables]
                non_trainable_variables = [
                    jnp.asarray(item) for item in nn.non_trainable_variables
                ]

                def apply_closure(params, nontrain, inputs):
                    return nn.stateless_call(params, nontrain, inputs)

            else:
                from qg_closure.ml.fno import apply_fno, load_fno

                nn = load_fno(model_dir / f"model_l{args.checkpoint}.eqx")
                trainable_variables = nn
                non_trainable_variables = ()

                def apply_closure(params, nontrain, inputs):
                    return apply_fno(params, inputs), nontrain

            def param_func(params, nontrain, qh, Mh, Rh, key):
                q = jnp.fft.irfft2(qh)
                inputs = Xscaler.standardise(q)
                if is_stochastic:
                    eta = jax.random.normal(key, q.shape, dtype=REAL_DTYPE)
                    inputs = jnp.concatenate((inputs, eta), axis=0)
                outputs, updated_nontrain = apply_closure(
                    params, nontrain, inputs[None]
                )
                tendency = Mscaler.invert_standardisation(
                    outputs.astype(REAL_DTYPE)
                )[0]
                tendency_h = jnp.fft.rfft2(tendency)
                tendency_h = tendency_h.at[:, 0, 0].set(0.0)
                return tendency_h * M_filter, updated_nontrain

            coarse.param_func = param_func

        integrate = coarse.generate_integration_fn(lead_steps, args.steps_per_day)

        def forecast_one(qh):
            zeros = jnp.zeros_like(qh)

            def compute_member(random_key):
                state = (
                    qh,
                    zeros,
                    zeros,
                    random_key,
                    0,
                    zeros,
                    trainable_variables,
                    non_trainable_variables,
                    None,
                    None,
                    None,
                )
                trajectory = integrate(state)[0]
                return jnp.concatenate((qh[None], trajectory))

            keys = jax.random.split(
                jax.random.PRNGKey(1), member_counts[name]
            )
            return jax.vmap(compute_member)(keys)

        if requested_devices > 1:
            forecast_batch = jax.pmap(forecast_one, devices=devices)
        else:
            forecast_batch = jax.jit(forecast_one)

        started = time()
        for start in range(0, len(missing), requested_devices):
            indices = missing[start:start + requested_devices]
            if requested_devices > 1:
                batch = initial_qh[jnp.asarray(indices)]
                valid_count = len(indices)
                if valid_count < requested_devices:
                    batch = jnp.concatenate(
                        (
                            batch,
                            jnp.repeat(batch[-1:], requested_devices - valid_count, axis=0),
                        ),
                        axis=0,
                    )
                forecasts = np.asarray(forecast_batch(batch), dtype=NP_COMPLEX_DTYPE)
            else:
                forecasts = np.asarray(
                    forecast_batch(initial_qh[indices[0]])[None],
                    dtype=NP_COMPLEX_DTYPE,
                )
            for offset, case in enumerate(indices):
                np.save(run_dir / f"qh_{case}.npy", forecasts[offset])
            completed = min(start + requested_devices, len(missing))
            if completed % 10 == 0 or completed == len(missing):
                print(f"{name}: generated {completed}/{len(missing)} missing cases")
        elapsed = int(time() - started)
        timing_rows.append((name, elapsed))
        print(f"{name}: completed in {elapsed}s")

    manifest = {
        "evaluation": "qg_failure_atlas_forecasts",
        "git_commit": git_commit(),
        "data_dir": str(args.data_dir.resolve()),
        "validation_file": str(validation_path),
        "output_dir": str(output),
        "lead_days": args.lead_days,
        "lead_steps": lead_steps,
        "steps_per_day": args.steps_per_day,
        "n_cases": args.n_cases,
        "checkpoint": args.checkpoint,
        "initial_condition_indices": initial_indices.tolist(),
        "independent_initial_condition_stride_steps": lead_steps,
        "forecast_shapes": {
            name: list(shape) for name, shape in forecast_shapes.items()
        },
        "forecast_dtype": str(expected_dtype),
        "model_dirs": {name: str(path) for name, path in model_dirs.items()},
        "models": [item[0] for item in model_specs],
        "model_member_counts": member_counts,
        "model_specs": [
            {
                "id": name,
                "architecture": architecture,
                "variant": variant,
                "workspace": None if workspace is None else str(workspace),
                "model_dir": (
                    None if name == "no_closure" else str(model_dirs[name])
                ),
                "is_stochastic": is_stochastic,
                "ensemble_members": member_counts[name],
            }
            for name, architecture, variant, workspace, is_stochastic in model_specs
        ],
        "jax_devices": [str(device) for device in devices],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "timings_seconds": dict(timing_rows),
    }
    (output / "forecast_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    with (output / "forecast_timings.tsv").open("w") as file:
        file.write("model\tseconds\n")
        for name, seconds in timing_rows:
            file.write(f"{name}\t{seconds}\n")
        file.write(f"total\t{sum(seconds for _, seconds in timing_rows)}\n")
    print(f"Forecast generation complete: {forecast_root}")


if __name__ == "__main__":
    main()
