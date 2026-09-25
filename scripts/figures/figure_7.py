"""
Figure 7: Snapshots of upper-layer potential vorticity after 100-year
free-running simulations.

Visualizes the final state with different closures:
- Top row: Coarse-grained reference, low-resolution without closure
- Bottom row: Online-trained deterministic, online-trained stochastic

Demonstrates variance collapse in deterministic models and successful
recovery of coherent structures and turbulent variability with online
stochastic training.

Outputs:
    figure_7.png
"""

import jax
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy
import cmocean
import pickle
import copy
from qg_closure.config import DATA_DIR, MODEL_DIR, FIGURE_DIR
from qg_closure.pipeline_config import COARSE_FACTOR
from qg_closure.analysis.plots import low_pass_spatial_filter
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model
# from cmap import define_diverging_colormap
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy
plt.ioff()

m = coarsen_model(Model.load(
    DATA_DIR / "nx1024" / "m.pkl"), factor=COARSE_FACTOR)
ssd_filter = m.mechanisms['spectral_filter'].exp_filter

qh_ref = np.load(
    DATA_DIR / "nx1024" / "validation_data.npy")[-1]

with open(DATA_DIR / "specs_val.pkl", "rb") as file:
    results = pickle.load(file)


models = ["no_closure",
          "deterministic",
          "stochastic",]

# Find which index in results['params_specs'] corresponds to each model
model_indices = []
for model_name in models:
    for idx in range(len(results['params_specs'])):
        if results['params_specs'][idx][0] == model_name:
            model_indices.append(idx)
            break

best_lengths_ind = [np.nanargmin(
    np.array(results['params_specs'][model_indices[i]][-1]), axis=0) for i in range(len(models))]

lss = [results['params_specs'][model_indices[i]][1]
       for i in range(len(models))]
best_lengths = [int(lss[i][best_lengths_ind[i]]) for i in range(len(models))]


def get_last_qh(i, length):
    return np.load(MODEL_DIR / models[i] / f"long_run_100yr_l{length}" / "qh_final.npy")


def plot_field_or_unstable(ax, model_idx, length, label, clim, m, ssd_filter=None):
    """
    Plot field snapshot or display 'Unstable' if simulation contains NaNs.

    Args:
        ax: matplotlib axis to plot on
        model_idx: index into models list
        length: window length for the simulation
        label: title for the subplot
        clim: color limits for the plot
        m: model object with grid
        ssd_filter: optional spectral filter to apply
    """
    try:
        qh = get_last_qh(model_idx, length)[0]

        # Check for NaNs or Infs
        if np.isnan(qh).any() or np.isinf(qh).any():
            # Display "Unstable" text
            ax.text(0.5, 0.5, 'Unstable', transform=ax.transAxes,
                    ha='center', va='center', fontsize=20)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
        else:
            # Apply filter if provided
            if ssd_filter is not None:
                qh = qh * ssd_filter

            # Plot the field
            qh_up, grid_up = upscale(qh, m.grid, upscale_factor=32)
            ax.pcolormesh(grid_up.x, grid_up.y, jnp.fft.irfft2(qh_up),
                          cmap=cmocean.cm.curl, clim=clim)
    except FileNotFoundError:
        # If file doesn't exist, also show as unstable
        ax.text(0.5, 0.5, 'Unstable', transform=ax.transAxes,
                ha='center', va='center', fontsize=20)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(label, fontsize=10)


def upscale(fh, grid, upscale_factor):
    grid_up = copy.deepcopy(grid)
    grid_up.n_x = grid.n_x * upscale_factor
    grid_up.n_y = grid.n_y * upscale_factor
    grid_up._construct_grids()
    filter = low_pass_spatial_filter(grid_up, grid)
    fh_up = jnp.zeros_like(grid_up.wv, dtype='complex128')
    fh_up = fh_up.at[filter].set(
        fh.flatten() * upscale_factor ** 2)
    return fh_up, grid_up


example_field = jnp.fft.irfft2(qh_ref[0] * ssd_filter)
clim = np.array((-float(jnp.abs(example_field).max()),
                 float(jnp.abs(example_field).max())))
clim *= 0.95


fig_labels = ['Coarse-grained high resolution',
              'Low resolution without closure',
              'Online-trained deterministic closure',
              'Online-trained stochastic closure']

fig, ax = plt.subplots(2, 2, figsize=(6, 6))

qh_up, grid_up = upscale(qh_ref[0] * ssd_filter, m.grid, upscale_factor=32)
ax.flatten()[0].pcolormesh(grid_up.x, grid_up.y, jnp.fft.irfft2(qh_up),
                           cmap=cmocean.cm.curl, clim=clim)
ax.flatten()[0].set_aspect('equal')
ax.flatten()[0].set_xticks([]), ax.flatten()[0].set_yticks([])
ax.flatten()[0].set_title(fig_labels[0], fontsize=10)


# Subplot 1: Coarse (no closure)
plot_field_or_unstable(ax.flatten()[1], 0, 1, fig_labels[1], clim, m)

# Subplot 2: Online-trained deterministic closure
plot_field_or_unstable(
    ax.flatten()[2], 1, best_lengths[1], fig_labels[2], clim, m)

# Subplot 3: Online-trained stochastic closure
plot_field_or_unstable(
    ax.flatten()[3], 2, best_lengths[2], fig_labels[3], clim, m)

fig.tight_layout()
plt.savefig(
    FIGURE_DIR / "figure_7.png",
    dpi=576)
plt.close('all')
