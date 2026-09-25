"""
Figure 2: Schematic of the generative neural network closure.

Visualizes the inputs and outputs of the CNN-based closure model in a
staggered overlay:
- Left side: instantaneous potential vorticity (q) for 2 layers and
  Gaussian noise (xi)
- Right side: corresponding model error correction (M) output for each
  layer

The schematic illustrates the generative formulation: M = G_theta(q, xi)

Outputs:
    figure_2_combined_cnn.pdf (combined schematic with q/xi inputs and
    M output)
"""

import os
import jax
import matplotlib.pyplot as plt
import numpy as np
import cmocean
import copy
import pickle
from qg_closure.config import DATA_DIR, MODEL_DIR, FIGURE_DIR
from qg_closure.analysis.plots import low_pass_spatial_filter
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model, coarsen_field, compute_m_filter
from qg_closure.pipeline_config import COARSE_RESOLUTION, COARSE_FACTOR
from qg_closure.ml.nn import PeriodicPad2D
from qg_closure.core.timesteppers import AB3

import matplotlib.patches as mpatches

os.environ["KERAS_BACKEND"] = "jax"
import keras as k  # noqa
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy
plt.ioff()

m_1024 = Model.load(DATA_DIR / "nx1024" / "m.pkl")
qh = np.load(DATA_DIR / "nx1024" / "qh_7009920.npy")
m_64 = coarsen_model(m_1024, factor=COARSE_FACTOR)
qh_coarse = coarsen_field(m_1024, qh, factor=COARSE_FACTOR)
qh_coarse_filtered = qh_coarse * m_64.mechanisms['spectral_filter'].exp_filter

# Adjust time step size to maintain CFL condition when coarsening
coarse_timestepper = AB3(m_64.timestepper.dt *
                         m_1024.grid.n_x // COARSE_RESOLUTION)
print(f"coarse dt: {coarse_timestepper.dt}")
m_64.timestepper = coarse_timestepper


def upscale(fh, grid, upscale_factor):
    grid_up = copy.deepcopy(grid)
    grid_up.n_x = grid.n_x * upscale_factor
    grid_up.n_y = grid.n_y * upscale_factor
    grid_up._construct_grids()
    filter = low_pass_spatial_filter(grid_up, grid)
    fh_up = jnp.zeros_like(grid_up.wv, dtype='complex128').at[filter].set(
        fh.flatten() * upscale_factor ** 2)
    return fh_up, grid_up


model_dir = MODEL_DIR / "stochastic"

nn_1 = k.saving.load_model(model_dir / f"nn_1_l{1200}.keras",
                           custom_objects={'PeriodicPad2D': PeriodicPad2D})


with open(model_dir / "Xscaler.pkl", "rb") as file:
    Xscaler = pickle.load(file)

with open(model_dir / "Mscaler.pkl", "rb") as file:
    Mscaler = pickle.load(file)

with open(model_dir / "Rscaler.pkl", "rb") as file:
    Rscaler = pickle.load(file)


M_filter = compute_m_filter(m_64.grid, COARSE_RESOLUTION)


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
    return Mh, eta


m_64.param_func = param_func

random_key = jax.random.PRNGKey(1)

random_key, subkey = jax.random.split(random_key, 2)
Mh, eta = m_64.param_func(
    nn_1.trainable_variables, nn_1.non_trainable_variables,
    qh_coarse_filtered, None, None, subkey)


# Offset for staggering (as fraction of axes)
offset = 0.10  # fraction of field width
width = 1 / (1 + 3 * offset)

# Staggered plot of channels and model error output (combined schematic)
# Define spacing between left and right halves (as fraction of total figure width)
center_spacing = 0.4  # Adjust this to tune the gap between left and right sides

# Up-scale q and noise fields to 2048 resolution for clarity
qh_up = jnp.zeros((qh_coarse_filtered.shape[0],) + upscale(
    qh_coarse_filtered[0], m_64.grid, upscale_factor=32)[0].shape, dtype='complex128')
for i in range(qh_coarse_filtered.shape[0]):
    qh_up_i, grid_up = upscale(
        qh_coarse_filtered[i], m_64.grid, upscale_factor=32)
    qh_up = qh_up.at[i].set(qh_up_i)

q_up = np.asarray(jnp.fft.irfft2(qh_up))

# Generate white noise field at higher resolution
eta_up = np.asarray(jax.random.normal(jax.random.PRNGKey(2), q_up.shape))

q0_lim_up = float(np.abs(q_up[0]).max())
q1_lim_up = float(np.abs(q_up[1]).max())
eta0_lim_up = float(np.abs(eta_up[0]).max()) * 0.5
eta1_lim_up = float(np.abs(eta_up[1]).max()) * 0.5

channels_up = [
    (q_up[0], 0, cmocean.cm.curl, -q0_lim_up, q0_lim_up),
    (q_up[1], 1, cmocean.cm.curl, -q1_lim_up, q1_lim_up),
    (eta_up[0], 2, 'RdBu', -eta0_lim_up, eta0_lim_up),
    (eta_up[1], 3, 'RdBu', -eta1_lim_up, eta1_lim_up),
]

# Upscale M fields to match q/eta resolution
Mh_up = jnp.zeros((Mh.shape[0],) + upscale(
    Mh[0], m_64.grid, upscale_factor=32)[0].shape, dtype='complex128')
for i in range(Mh.shape[0]):
    Mh_up_i, _ = upscale(Mh[i], m_64.grid, upscale_factor=32)
    Mh_up = Mh_up.at[i].set(Mh_up_i)

M_up = np.asarray(jnp.fft.irfft2(Mh_up))

M0_lim_up = float(np.abs(M_up[0]).max())
M1_lim_up = float(np.abs(M_up[1]).max())

channels_M_up = [
    (M_up[0], 0, cmocean.cm.curl, -M0_lim_up, M0_lim_up),
    (M_up[1], 1, cmocean.cm.curl, -M1_lim_up, M1_lim_up),
]

# Create combined figure with q/eta inputs on left, M output on right
fig = plt.figure(figsize=(20 * (1 + center_spacing), 10))

left_section_width = 0.5 / (1 + center_spacing)

# Left side: upscaled q and eta channels (inputs to closure)
for data, idx, cmap, vmin, vmax in channels_up[::-1]:
    left = 0. + idx * offset * width * left_section_width
    bottom = 1 - idx * offset * width - width
    ax = fig.add_axes([left, bottom, width * left_section_width, width])
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')
    ax.set_facecolor('white')
    # Add thick black edge
    rect = mpatches.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                              fill=False, edgecolor='black', linewidth=4)
    ax.add_patch(rect)

# Right side: M fields (model error output, flush with right edge)
vertical_center_offset = width * offset
for data, idx, cmap, vmin, vmax in channels_M_up[::-1]:
    left = 1.0 - width * left_section_width + \
        (idx - 1) * offset * width * left_section_width
    bottom = 1 - idx * offset * width - width - vertical_center_offset
    ax = fig.add_axes([left, bottom, width * left_section_width, width])
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')
    ax.set_facecolor('white')
    # Add thick black edge
    rect = mpatches.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                              fill=False, edgecolor='black', linewidth=4)
    ax.add_patch(rect)

plt.savefig(FIGURE_DIR / "figure_2_combined_cnn.pdf")
plt.close('all')
