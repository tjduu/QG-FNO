"""Utilities."""
import copy
from qg_closure.core.model import Model
from qg_closure.core.mechanisms import SpectralFilter, QGDynamicsWithFourierSmoothing
from qg_closure.analysis.diagnostics import spectral_variance
from qg_closure.precision import COMPLEX_DTYPE
import jax
import numpy as np
import os
from natsort import natsorted
jnp = jax.numpy


def coarsen_model(m, factor=8):
    grid = copy.deepcopy(m.grid)
    grid.n_x = m.grid.n_x // factor
    grid.n_y = m.grid.n_y // factor
    grid._construct_grids()
    grid._initialise_inversion_matrix()
    old_qg = m.mechanisms['QG']
    mechanisms = {'QG': QGDynamicsWithFourierSmoothing(  # Note Smoothing.
        grid, m.timestepper.dt,
        old_qg.U_1, old_qg.U_2, old_qg.beta, old_qg.gamma),
        'spectral_filter': SpectralFilter(grid)}
    timestepper = copy.deepcopy(m.timestepper)
    model = Model(grid, mechanisms, timestepper)
    model.mechanisms['QG']._initialise_base_state_forcing()
    return model


def low_pass_spatial_filter(grid_up, grid):
    """ Construct a low pass filter.
    """
    kx_max = grid.n_x // 2 * grid.dk_x
    ky_max = grid.n_y // 2 * grid.dk_y
    return ((grid_up.kx <= kx_max) * (grid_up.ky <= ky_max)
            * (-grid_up.ky < ky_max))


def compute_m_filter(grid, resolution):
    """Compute high-pass filter for closure parameterization output.

    Filters out wavenumbers below the coarse grid Nyquist frequency,
    ensuring closure only affects unresolved scales.

    Parameters
    ----------
    grid : Grid
        Coarse model grid with wavenumber array `wv`
    resolution : int
        Coarse grid resolution (n_x = n_y = resolution)

    Returns
    -------
    jax.Array
        High-pass filter in wavenumber space with shape (1, n_y, n_x)
    """
    return ((grid.wv / grid.wv[resolution // 2, resolution // 2]) ** 2)[None]


def coarsen_field(m, field, factor=8):
    """Returns coarsened version of input field, assumed to be transformed.
    """
    coarse_grid = copy.deepcopy(m.grid)
    coarse_grid.n_x = m.grid.n_x // factor
    coarse_grid.n_y = m.grid.n_y // factor
    coarse_grid._construct_grids()
    filter = low_pass_spatial_filter(m.grid, coarse_grid)
    coarse_field = jnp.zeros((2, coarse_grid.n_ky, coarse_grid.n_kx),
                             dtype=COMPLEX_DTYPE)
    coarse_field = coarse_field.at[0, :].set(
        field[0, filter].reshape(coarse_field[0].shape) / factor ** 2)
    coarse_field = coarse_field.at[1].set(
        field[1, filter].reshape(coarse_field[0].shape) / factor ** 2)
    return coarse_field


def JMcW(model, seed=1):
    """
    Initial condition from J. McWilliams' 1984 JFM paper.
    """
    key = jax.random.key(seed)
    ckappa = jnp.where(model.grid.wv != 0, model.grid.wv2_nd ** -
                       1.5 * jnp.tanh(model.grid.wv2_nd ** 0.5 / 16) ** 2, 0.)
    nhx, nhy = model.grid.wv2.shape
    Pi_hat = jax.random.normal(key, (nhx, nhy))
    oldkey, key = jax.random.split(key)
    Pi_hat += 1j * jax.random.normal(key, (nhx, nhy))
    Pi_hat *= ckappa
    Pi = jnp.fft.irfft2(Pi_hat[:, :])
    Pi = Pi - Pi.mean()
    Pi_hat = jnp.fft.rfft2(Pi)
    KEaux = 0.5 * spectral_variance(model, model.grid.wv * Pi_hat)
    pik = (Pi_hat / jnp.sqrt(KEaux))
    zik = -model.grid.wv2 * pik
    return zik.astype(COMPLEX_DTYPE)


class Scaler:
    """
    Class for scaling data by standardisation. Includes methods for inverting
    the scaling of data and related probability densities, means and
    covariances.
    """

    def __init__(self, X, avoid_nan=False):
        assert len(X.shape) > 1, "X must have dimension greater than 1."
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        if avoid_nan:
            self.std = std.at[std == 0.].set(1.)
        else:
            self.std = std

    def standardise(self, X):
        return (X - self.mean) / self.std

    def invert_standardisation(self, X):
        return (X * self.std) + self.mean

    def invert_standardisation_prob(self, prob):
        return prob / self.std.prod()

    def invert_standardisation_log_prob(self, prob):
        return prob - jnp.log(self.std.prod())

    def invert_standardisation_loc(self, loc):
        return self.invert_standardisation(loc)

    def invert_standardisation_cov(self, cov):
        """Watch out for case that event shape has dimension greater than 1.
        """
        return cov * (self.std[:, None] @ self.std[None, :])


class Scaler_np:
    """
    Class for scaling data by standardisation. Includes methods for inverting
    the scaling of data and related probability densities, means and
    covariances.
    """

    def __init__(self, X, avoid_nan=False):
        assert len(X.shape) > 1, "X must have dimension greater than 1."
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        if avoid_nan:
            std[std == 0.] = 1.
        self.std = std

    def standardise(self, X):
        return (X - self.mean) / self.std

    def invert_standardisation(self, X):
        return (X * self.std) + self.mean

    def invert_standardisation_prob(self, prob):
        return prob / self.std.prod()

    def invert_standardisation_log_prob(self, prob):
        return prob - np.log(self.std.prod())

    def invert_standardisation_loc(self, loc):
        return self.invert_standardisation(loc)

    def invert_standardisation_cov(self, cov):
        """Watch out for case that event shape has dimension greater than 1.
        """
        return cov * (self.std[:, None] @ self.std[None, :])


def scaler_numpy_to_jax(scaler_np):
    """Convert a Scaler_np instance to a Scaler instance."""
    scaler = Scaler(jnp.array([[0., ], ]))
    scaler.mean = jnp.array(scaler_np.mean)
    scaler.std = jnp.array(scaler_np.std)
    return scaler


def batch(data_dir):
    """Batch directory of qh into a single array."""
    # Get all files and filter for qh_<number>.npy (exclude qh_final.npy)
    files = [f for f in os.listdir(data_dir)
             if f.startswith("qh_") and f.endswith(".npy") and f != "qh_final.npy" and f != "qh.npy"]
    files = natsorted(files)

    if len(files) == 0:
        print(f"Warning: No qh_*.npy files found in {data_dir}")
        return

    qh = []
    for file in files:
        try:
            qh.append(np.load(data_dir / file, allow_pickle=True))
        except Exception as e:
            print(f"Warning: Could not load {file}: {e}")
            continue

    if len(qh) == 0:
        print(f"Warning: No valid qh files could be loaded from {data_dir}")
        return

    stacked = np.stack(qh)
    np.save(data_dir / "qh.npy", stacked)
    print(stacked.shape)
