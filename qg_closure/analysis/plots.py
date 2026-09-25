"""Plotting functions for standard plots.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import jax
from qg_closure.config import FIGURE_DIR
jnp = jax.numpy
fft_lib = jnp.fft
plt.ioff()


def plot_field(model, field, halfrange=None,
               filename=None,
               cmap='RdBu_r', dpi=576, colorbar=True, centred_norm=True,
               show=False):
    if filename is None:
        filename = FIGURE_DIR / 'tmp_field.png'
    fig, ax = plt.subplots()
    if centred_norm:
        norm = mpl.colors.CenteredNorm(halfrange=halfrange)
    else:
        norm = None
    pc = ax.pcolormesh(model.grid.x, model.grid.y, field, norm=norm,
                       cmap=cmap)
    ax.set_xlim(0., model.grid.L_x)
    ax.set_ylim(0., model.grid.L_y)
    ax.set_aspect('equal')
    if colorbar:
        fig.colorbar(pc)
    fig.tight_layout()
    if not show:
        plt.savefig(filename, dpi=dpi)
        plt.close()
    else:
        plt.show()


def plot_stacked_fields(model, field, halfrange=None,
                        filename=None,
                        cmap='RdBu_r', dpi=576, colorbar=True,
                        centred_norm=True, show=False):
    if filename is None:
        filename = FIGURE_DIR / 'tmp_stacked_field.png'
    fig, ax = plt.subplots()
    if centred_norm:
        norm = mpl.colors.CenteredNorm(halfrange=halfrange)
    else:
        norm = None
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.view_init(elev=24, azim=-60, roll=0)
    ax.contourf(model.grid.x, model.grid.y, field[1], levels=100, zdir='z',
                # norm=norm,
                offset=0, cmap=cmap)
    ax.contourf(model.grid.x, model.grid.y, field[0], levels=100, zdir='z',
                # norm=norm,
                offset=1, cmap=cmap)
    ax.set_xlim3d(0., model.grid.L_x)
    ax.set_ylim3d(0., model.grid.L_y)
    ax.set_zlim3d(-1, 2)
    ax.set_axis_off()
    # ax.set_aspect('equal')
    # if colorbar:
    #     fig.colorbar(pc)
    fig.tight_layout()
    if not show:
        plt.savefig(filename, dpi=dpi, transparent=True)
        plt.close()
    else:
        plt.show()


def low_pass_spatial_filter(grid_up, grid):
    """ Construct a low pass filter.
    """
    kx_max = grid.n_x // 2 * grid.dk_x
    ky_max = grid.n_y // 2 * grid.dk_y
    return ((grid_up.kx <= kx_max) * (grid_up.ky <= ky_max)
            * (-grid_up.ky < ky_max))
