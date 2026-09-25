"""
Figure 1: Snapshots comparing high-resolution, coarse-grained, and
low-resolution dynamics.

Visualizes potential vorticity anomaly at:
- High resolution (complete system simulation)
- Coarse-grained high resolution (resolved component after coarse
  graining)
- Low resolution without parameterization (unresolved dynamics not
  represented)

Outputs:
    figure_1.png
"""

import jax
import matplotlib.pyplot as plt
import numpy as np
import cmocean
import copy
from qg_closure.config import DATA_DIR, MODEL_DIR, FIGURE_DIR
from qg_closure.pipeline_config import COARSE_FACTOR
from qg_closure.analysis.plots import low_pass_spatial_filter
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model, coarsen_field

jax.config.update("jax_enable_x64", True)
jnp = jax.numpy
plt.ioff()

m_1024 = Model.load(DATA_DIR / "nx1024" / "m.pkl")
qh = np.load(DATA_DIR / "nx1024" / "qh_7009920.npy")
m_64 = coarsen_model(m_1024, factor=COARSE_FACTOR)
qh_coarse = coarsen_field(m_1024, qh, factor=COARSE_FACTOR)
qh_coarse_filtered = qh_coarse * m_64.mechanisms['spectral_filter'].exp_filter

qh_noparam = np.load(MODEL_DIR / "no_closure/long_run_100yr_l1/qh_final.npy")


def upscale(fh, grid, upscale_factor):
    grid_up = copy.deepcopy(grid)
    grid_up.n_x = grid.n_x * upscale_factor
    grid_up.n_y = grid.n_y * upscale_factor
    grid_up._construct_grids()
    filter = low_pass_spatial_filter(grid_up, grid)
    fh_up = jnp.zeros_like(grid_up.wv, dtype='complex128').at[filter].set(
        fh.flatten() * upscale_factor ** 2)
    return fh_up, grid_up


example_field = jnp.fft.irfft2(qh_coarse_filtered)
clim = np.abs(jnp.abs(example_field).max()) * np.array([-0.95, 0.95])

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.5))
axes = ax.flatten()


def plot_field(axis, grid, qh, title):
    axis.pcolormesh(grid.x, grid.y, jnp.fft.irfft2(qh),
                    cmap=cmocean.cm.curl, clim=clim)
    axis.set_aspect('equal')
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title)


qh_up, grid_up = upscale(qh[0], m_1024.grid, upscale_factor=2)
qh_coarse_filtered_up, _ = upscale(
    qh_coarse_filtered[0], m_64.grid, upscale_factor=32)
qh_noparam_up, _ = upscale(qh_noparam[0], m_64.grid, upscale_factor=32)

plot_field(axes[0], grid_up, qh_up, "High resolution")
plot_field(axes[1], grid_up, qh_coarse_filtered_up,
           "Coarse-grained high resolution")
plot_field(axes[2], grid_up, qh_noparam_up,
           "Low resolution without closure")

fig.tight_layout()
plt.savefig(FIGURE_DIR / "figure_1.png", dpi=576)
plt.close('all')
