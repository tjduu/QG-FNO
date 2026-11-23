"""Generate short-term ensemble forecasts (weather runs) for energy score evaluation.

Runs 50 independent weather simulations (~30 days each) starting from 50 different
initial conditions in the validation data, at multiple window lengths. These are used
to compute finite-time energy scores in energy_score_vs_time.py.
"""

from qg_closure.core.timesteppers import AB3
from qg_closure.utils import coarsen_model, compute_m_filter
from qg_closure.ml.nn import PeriodicPad2D
from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.precision import (
    COMPLEX_DTYPE,
    ENABLE_X64,
    MIXED_PRECISION,
    NP_COMPLEX_DTYPE,
    REAL_DTYPE,
)
from qg_closure.core.model import Model
from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.pipeline_config import (
    WINDOW_LENGTHS, COARSE_RESOLUTION, COARSE_TIMESTEPS_PER_DAY, LEAD_N,
    N_WEATHERS, N_SAMPLES
)
import os
from pathlib import Path
import numpy as np
import pickle
import jax
import jax.numpy as jnp
from time import time

os.environ["KERAS_BACKEND"] = "jax"
import keras as k  # noqa

k.config.enable_unsafe_deserialization()


# Models: (model_name, is_deterministic). QG_MODELS may select a subset.
ALL_MODELS = [
    ("no_closure", True),
    ("deterministic", True),
    ("stochastic", False),
    ("deterministic_fno", True),
    ("deterministic_fno_local", True),
    ("deterministic_fno_m28w7", True),
    ("deterministic_fno_m32w12", True),
    ("deterministic_fno_m16w24", True),
    ("deterministic_fno_m16w24_fp32", True),
    ("stochastic_fno", False),
    ("stochastic_fno_m16w24", False),
    ("stochastic_fno_m16w24_fp32", False),
]
requested_models = {
    item.strip() for item in os.environ.get(
        "QG_MODELS", "no_closure,deterministic,stochastic"
    ).split(",") if item.strip()
}
unknown_models = requested_models.difference(name for name, _ in ALL_MODELS)
if unknown_models:
    raise ValueError(f"Unknown QG_MODELS entries: {sorted(unknown_models)}")
MODELS = [model for model in ALL_MODELS if model[0] in requested_models]


def run_weather(model_name, is_deterministic, length):
    """Run N_WEATHERS ensemble forecasts at a given window length."""
    print(f"Precision: x64={ENABLE_X64}, mixed_bfloat16={MIXED_PRECISION}")
    # Setup directories
    if model_name == "no_closure":
        run_dir = MODEL_DIR / model_name / f"weather_runs_l{length}"
        param_func = None
        nn_1 = None
        architecture = None
    else:
        model_dir = MODEL_DIR / model_name
        run_dir = model_dir / f"weather_runs_l{length}"
        architecture = CLOSURE_VARIANTS[model_name]["architecture"]

        # Load trained closure
        if architecture == "fno":
            from qg_closure.ml.fno import apply_fno, load_fno

            nn_1 = load_fno(model_dir / f"model_l{length}.eqx")
        else:
            nn_1 = k.saving.load_model(
                str(model_dir / f"nn_1_l{length}.keras"),
                custom_objects={"PeriodicPad2D": PeriodicPad2D})

        with open(model_dir / "Xscaler.pkl", "rb") as file:
            Xscaler = pickle.load(file)
        with open(model_dir / "Mscaler.pkl", "rb") as file:
            Mscaler = pickle.load(file)

    run_dir.mkdir(parents=True, exist_ok=True)

    # Check if weather runs already completed
    all_files_exist = all(
        (run_dir / f"qh_{i}.npy").exists() for i in range(N_WEATHERS))
    if all_files_exist:
        print(f"  All {N_WEATHERS} weather runs already exist, skipping.")
        return

    # Load base model
    m = Model.load(str(DATA_DIR / "nx1024" / "m.pkl"))
    m_coarse = coarsen_model(m, factor=m.grid.n_x // COARSE_RESOLUTION)
    filter_exp = np.array(
        m_coarse.mechanisms["spectral_filter"].exp_filter).copy()

    # Adjust coarse timestepper
    coarse_timestepper = AB3(
        m_coarse.timestepper.dt * m.grid.n_x // COARSE_RESOLUTION)
    print(f"Fine dt: {m.timestepper.dt}. Coarse dt: {coarse_timestepper.dt}")
    m_coarse.timestepper = coarse_timestepper

    # Load validation ICs (take every LEAD_N-th one for independence)
    qhs = jnp.load(DATA_DIR / "nx1024" / "validation_data.npy")[
        : N_WEATHERS * LEAD_N: LEAD_N]
    qhs = qhs.astype(COMPLEX_DTYPE) * filter_exp

    # Define closure param_func (deterministic or stochastic)
    if model_name != "no_closure":
        M_filter = compute_m_filter(m_coarse.grid, COARSE_RESOLUTION)

        def apply_closure(trainable_variables, non_trainable_variables, inputs):
            if architecture == "fno":
                return apply_fno(trainable_variables, inputs), non_trainable_variables
            return nn_1.stateless_call(
                trainable_variables, non_trainable_variables, inputs
            )

        if is_deterministic:
            def param_func(trainable_variables, non_trainable_variables, qh, Mh, Rh, key):
                q = jnp.fft.irfft2(qh)
                outputs, updated_non_trainable_variables = apply_closure(
                    trainable_variables, non_trainable_variables,
                    Xscaler.standardise(q)[None])
                tM = Mscaler.invert_standardisation(
                    outputs.astype(REAL_DTYPE))[0]
                Mh = jnp.fft.rfft2(tM)
                Mh = Mh.at[:, 0, 0].set(0.)
                Mh *= M_filter
                return Mh, updated_non_trainable_variables
        else:
            def param_func(trainable_variables, non_trainable_variables, qh, Mh, Rh, key):
                q = jnp.fft.irfft2(qh)
                eta = jax.random.normal(key, q.shape)
                outputs, updated_non_trainable_variables = apply_closure(
                    trainable_variables, non_trainable_variables,
                    jnp.concatenate((Xscaler.standardise(q), eta), axis=0)[None])
                tM = Mscaler.invert_standardisation(
                    outputs.astype(REAL_DTYPE))[0]
                Mh = jnp.fft.rfft2(tM)
                Mh = Mh.at[:, 0, 0].set(0.)
                Mh *= M_filter
                return Mh, updated_non_trainable_variables

    m_coarse.param_func = param_func

    # Integration function
    integrate = m_coarse.generate_integration_fn(
        LEAD_N, COARSE_TIMESTEPS_PER_DAY)

    n_samples = 1 if is_deterministic else N_SAMPLES
    requested_devices = int(os.environ.get("QG_NUM_GPUS", "1"))
    if requested_devices < 1:
        raise ValueError("QG_NUM_GPUS must be positive")
    if jax.local_device_count() != requested_devices:
        raise RuntimeError(
            f"QG_NUM_GPUS={requested_devices}, but JAX found "
            f"{jax.local_device_count()} local devices"
        )
    devices = jax.local_devices()[:requested_devices]

    def sample_weather(qh):
        if model_name == "no_closure":
            state = (
                qh,
                jnp.zeros_like(qh),
                jnp.zeros_like(qh),
                jax.random.PRNGKey(1),
                0,
                jnp.zeros_like(qh),
                None,
                None,
                None,
                None,
                None,
            )
        else:
            if architecture == "fno":
                trainable_variables = nn_1
                non_trainable_variables = ()
            else:
                trainable_variables = nn_1.trainable_variables
                non_trainable_variables = nn_1.non_trainable_variables
            state = (
                qh,
                jnp.zeros_like(qh),
                jnp.zeros_like(qh),
                jax.random.PRNGKey(1),
                0,
                jnp.zeros_like(qh),
                trainable_variables,
                non_trainable_variables,
                None,
                None,
                None,
            )

        def compute_sample(random_key):
            state_i = state[:3] + (random_key,) + state[4:]
            traj = integrate(state_i)
            return jnp.concatenate((state[0][None], traj[0]))

        compute_samples = jax.vmap(compute_sample)
        random_keys = jax.random.split(state[3], n_samples)
        sample_qh = compute_samples(random_keys)
        return sample_qh

    # One stable compilation boundary. With multiple GPUs, each device runs a
    # different weather initial condition while retaining the complete member
    # ensemble for that case.
    if requested_devices > 1:
        sample_weather_batch = jax.pmap(sample_weather, devices=devices)
    else:
        sample_weather_batch = jax.jit(sample_weather)

    # Generate samples
    print(f"Running {N_WEATHERS} weathers with length {length} (timesteps).")

    # Ensure run_dir is created
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create {run_dir}: {e}")
        raise

    t0 = time()

    if requested_devices > 1:
        print(
            f"Weather data parallelism: {requested_devices} devices, one "
            "initial condition per device"
        )
        for start in range(0, len(qhs), requested_devices):
            stop = min(start + requested_devices, len(qhs))
            batch = qhs[start:stop]
            valid_count = stop - start
            if valid_count < requested_devices:
                padding = jnp.repeat(
                    batch[-1:], requested_devices - valid_count, axis=0
                )
                batch = jnp.concatenate((batch, padding), axis=0)
            forecasts = np.asarray(
                sample_weather_batch(batch), dtype=NP_COMPLEX_DTYPE
            )
            for offset in range(valid_count):
                np.save(run_dir / f"qh_{start + offset}.npy", forecasts[offset])
    else:
        for i in range(len(qhs)):
            np.save(
                run_dir / f"qh_{i}.npy",
                np.asarray(sample_weather_batch(qhs[i]), dtype=NP_COMPLEX_DTYPE),
            )

    elapsed = time() - t0
    print(f"Completed in {elapsed:.0f} seconds.")


if __name__ == "__main__":
    for model_name, is_deterministic in MODELS:
        print(
            f"\nProcessing model: {model_name} (deterministic={is_deterministic})")
        for length in WINDOW_LENGTHS:
            print(f"  Doing length {length}.")
            run_weather(model_name, is_deterministic, length)
