"""Script to run (parameterised) models and save data at regular intervals.
"""

from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.pipeline_config import (
    WINDOW_LENGTHS, COARSE_RESOLUTION, FINE_RESOLUTION,
    LONG_RUN_SAMPLE_INTERVAL, LONG_RUN_YEARS, DAYS_PER_YEAR,
    RANDOM_SEED, COARSE_TIMESTEPS_PER_DAY
)
from qg_closure.utils import coarsen_model, batch
from qg_closure.ml.nn import JamesNet
from qg_closure.ml.training import train
import qg_closure.analysis.plots as plots
from qg_closure.core.timesteppers import AB3
import os
import jax
import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import cmocean
from time import time
from pathlib import Path
from qg_closure.core.model import Model
from qg_closure.ml.nn import PeriodicPad2D
os.environ["KERAS_BACKEND"] = "jax"
import keras as k  # noqa
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy
plt.ioff()


# Models: (model_name, mode)
MODELS = [
    ("no_closure", None),
    ("deterministic", "deterministic"),
    ("stochastic", "stochastic"),
]


def run(model_name, mode, length):
    data_dir = DATA_DIR / f"nx{FINE_RESOLUTION}"
    data_file = "training_data.npy"
    model_dir = MODEL_DIR / model_name
    run_dir = model_dir / f"long_run_{LONG_RUN_YEARS}yr_l{length}"

    # Create output directory
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create {run_dir}: {e}")
        raise

    # Check if we can skip computation
    if (run_dir / "qh.npy").exists():
        print(f"  Output already exists, skipping.")
        return

    # Check if simulation completed but batching failed
    qh_files = list(run_dir.glob("qh_*.npy"))
    # Filter out qh_final.npy to count only timestep files
    qh_timestep_files = [f for f in qh_files if f.name != "qh_final.npy"]

    if len(qh_timestep_files) > 0 and (run_dir / "qh_final.npy").exists():
        print(
            f"  Found {len(qh_timestep_files)} existing timestep files. Re-batching...")
        batch(run_dir)
        return

    X = np.load(data_dir / data_file)

    # Options
    coarse_n_x = COARSE_RESOLUTION
    coarse_ssd = True

    # Load trained networks
    if mode is not None:
        nn_1 = k.saving.load_model(model_dir / f"nn_1_l{length}.keras",
                                   custom_objects={'PeriodicPad2D': PeriodicPad2D})

    m = Model.load(data_dir / "m.pkl")
    m_coarse = coarsen_model(m, factor=m.grid.n_x // coarse_n_x)

    filter = np.array(m_coarse.mechanisms['spectral_filter'].exp_filter).copy()

    if not coarse_ssd:
        del m_coarse.mechanisms['spectral_filter']

    # Adjust time step size
    coarse_timestepper = AB3(
        m_coarse.timestepper.dt * m.grid.n_x // coarse_n_x)
    print(f"Fine dt: {m.timestepper.dt}.")
    print(f"coarse dt: {coarse_timestepper.dt}")
    m_coarse.timestepper = coarse_timestepper

    # Filter data
    X *= filter
    qh = X[0].copy()
    del X

    if mode is not None:
        with open(model_dir / r"Xscaler.pkl", "rb") as file:
            Xscaler = pickle.load(file)

        with open(model_dir / r"Mscaler.pkl", "rb") as file:
            Mscaler = pickle.load(file)

        with open(model_dir / r"Rscaler.pkl", "rb") as file:
            Rscaler = pickle.load(file)

        # High pass filter for parameterisation.
        M_filter = ((m_coarse.grid.wv / m_coarse.grid.wv[
            coarse_n_x // 2, coarse_n_x // 2]) ** 2)[None]

    if mode == 'deterministic':
        def param_func(
                trainable_variables, non_trainable_variables,
                qh, Mh, Rh, key):
            q = jnp.fft.irfft2(qh)
            M = jnp.fft.irfft2(Mh)
            outputs, updated_non_trainable_variables = nn_1.stateless_call(
                trainable_variables, non_trainable_variables,
                Xscaler.standardise(q)[None])
            tM = Mscaler.invert_standardisation(outputs)[0]
            Mh = jnp.fft.rfft2(tM)
            Mh = Mh.at[:, 0, 0].set(0.)
            Mh *= M_filter
            return Mh, updated_non_trainable_variables

    elif mode == 'stochastic':
        def param_func(
                trainable_variables, non_trainable_variables,
                qh, Mh, Rh, key):
            q = jnp.fft.irfft2(qh)
            eta = jax.random.normal(key, q.shape)
            outputs, updated_non_trainable_variables = nn_1.stateless_call(
                trainable_variables, non_trainable_variables,
                jnp.concatenate(
                    (Xscaler.standardise(q), eta),
                    axis=0)[None])
            tM = Mscaler.invert_standardisation(outputs)[0]
            Mh = jnp.fft.rfft2(tM)
            Mh = Mh.at[:, 0, 0].set(0.)
            Mh *= M_filter
            return Mh, updated_non_trainable_variables
    else:
        param_func = None
        aux_func = None

    m_coarse.param_func = param_func

    import matplotlib as mpl  # noqa
    import matplotlib.pyplot as plt  # noqa

    def test(interval_n, N):
        integrate = m_coarse.generate_integration_fn(interval_n, interval_n)

        if mode is not None:
            state = (qh, jnp.zeros_like(qh), jnp.zeros_like(qh), jax.random.PRNGKey(RANDOM_SEED), 0,
                     jnp.zeros_like(qh),
                     nn_1.trainable_variables, nn_1.non_trainable_variables,
                     None, None, None)
        else:
            state = (qh, jnp.zeros_like(qh), jnp.zeros_like(qh), jax.random.PRNGKey(RANDOM_SEED), 0,
                     jnp.zeros_like(qh),
                     None, None,
                     None, None, None)

        cmax = jnp.abs(jnp.fft.irfft2(qh)[0]).max()

        tn = 0
        jnp.save(run_dir / f"qh_{tn}.npy", qh)

        for i in range(1, N + 1):
            traj = integrate(state)

            tn = traj[4][-1]
            print(tn)
            jnp.save(run_dir / f"qh_{tn}.npy", traj[0][-1])

            if mode is not None:
                state = (traj[0][-1], jnp.zeros_like(qh), jnp.zeros_like(qh),
                         jax.random.PRNGKey(RANDOM_SEED), tn,
                         jnp.zeros_like(qh),
                         nn_1.trainable_variables, nn_1.non_trainable_variables,
                         None, None, None)
            else:
                state = (traj[0][-1], jnp.zeros_like(qh), jnp.zeros_like(qh),
                         jax.random.PRNGKey(RANDOM_SEED), tn,
                         jnp.zeros_like(qh),
                         None, None,
                         None, None, None)

            if jnp.isnan(traj[0][-1]).any():
                print("Run became unstable.")
                break

        plots.plot_field(m_coarse, jnp.fft.irfft2(state[0])[0],
                         filename=run_dir / 'q_upper.png',
                         cmap=cmocean.cm.curl)
        plots.plot_field(m_coarse, jnp.fft.irfft2(state[0])[1],
                         filename=run_dir / 'q_lower.png',
                         cmap=cmocean.cm.curl)

        plots.plot_stacked_fields(m_coarse, jnp.fft.irfft2(state[0]),
                                  filename=run_dir / 'q_stacked.png',
                                  show=False, cmap=cmocean.cm.curl)

        plots.plot_stacked_fields(
            m_coarse, jnp.fft.irfft2(state[0]) +
            m_coarse.mechanisms['QG'].beta_vec[:, :1, :1] * m_coarse.grid.y,
            filename=run_dir /
            'Q_stacked.png', show=False, cmap=cmocean.cm.curl)

        return state[0]

    t0 = time()
    # Save every LONG_RUN_SAMPLE_INTERVAL coarse timesteps
    # Run for LONG_RUN_YEARS total
    interval_n = LONG_RUN_SAMPLE_INTERVAL
    # Calculate number of intervals: (days per run) / (days per interval)
    days_per_interval = LONG_RUN_SAMPLE_INTERVAL / \
        COARSE_TIMESTEPS_PER_DAY  # Convert coarse timesteps to days
    n_intervals = int((DAYS_PER_YEAR * LONG_RUN_YEARS) / days_per_interval)
    qh_final = test(interval_n, n_intervals)
    T0 = time() - t0
    print(f"Took {T0:.0f} seconds.")

    # Save final state for figure scripts (100-year endpoint)
    jnp.save(run_dir / "qh_final.npy", qh_final)

    # Batch individual qh_*.npy files into a single qh.npy for spectrum computation
    print(f"Batching qh files in {run_dir}...")
    batch(run_dir)


lengths = WINDOW_LENGTHS

for model_name, mode in MODELS:
    print(f"\n{'='*80}")
    print(f"Model: {model_name}")
    print(f"{'='*80}")

    # Note: no_closure doesn't depend on window length, but we run it for each
    # length to maintain consistent directory structure for downstream scripts
    for length in lengths:
        print(f"  Window length: {length}")
        run(model_name, mode, length)
