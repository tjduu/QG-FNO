"""
A module for computing spatial statistics of a `Model` instance.
"""

import jax.numpy as jnp
from qg_closure.precision import REAL_DTYPE


def spectral_variance(model, fh):
    """Calculate spectral variance from real fft'ed field, fh.

    Note since we use real fft we have to nominally double the contribution
    from most modes with the exception of those in the first and last column of
    fh.
    """

    var_dens = 2. * jnp.abs(fh) ** 2
    var_dens = var_dens.at[..., 0].set(var_dens[..., 0] / 2)
    var_dens = var_dens.at[..., -1].set(var_dens[..., -1] / 2)
    return var_dens.sum(axis=(-1, -2), dtype=REAL_DTYPE) / (
        model.grid.n_x ** 2 * model.grid.n_y ** 2)


def EKE_spectrum(model, qh):
    """Calculate the kinetic energy spectrum for each layer.
    """
    ph = model.grid._ph_from_qh(qh)
    return model.grid.wv2 * jnp.abs(ph) ** 2 / (
        model.grid.n_x ** 2 * model.grid.n_y ** 2)


def isotropic_spectrum(model, spectrum):
    """Calculate an isotropic spectrum from a 2D spectrum.
    """
    kmax = model.grid.kx.max()
    dkr = jnp.sqrt(model.grid.dk_x ** 2 + model.grid.dk_y ** 2)
    kr = jnp.arange(dkr / 2., kmax + dkr, dkr)
    iso_spec = jnp.zeros((2, kr.size))

    for i in range(kr.size):
        iso_spec = iso_spec.at[:, i].set(
            jnp.where(
                (model.grid.wv >= kr[i] - dkr / 2)
                & (model.grid.wv <= kr[i] + dkr / 2),
                spectrum, 0).sum(axis=(-1, -2)
                                 ) * kr[i] * jnp.pi / (
                model.grid.dk_x * model.grid.dk_y)
        )

    return kr, iso_spec


def isotropic_EKE_spectrum(model, qh):
    """Calculate isotropic energy spectrum.
    """
    return isotropic_spectrum(model, EKE_spectrum(model, qh))


def height_averaged_isotropic_EKE_spectrum(model, qh):
    kr, iso_spec = isotropic_EKE_spectrum(model, qh)
    h_averaged = (model.grid.H_1 * iso_spec[0] + model.grid.H_2 *
                  iso_spec[1]) / (model.grid.H_1 + model.grid.H_2)
    return kr, h_averaged
