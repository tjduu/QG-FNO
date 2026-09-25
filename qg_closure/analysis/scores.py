"""Skill scores for forecasts."""


import jax
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy


def safe_norm(x, axis=None):
    """Adds an epsilon to jax.linalg.norm to avoid the issue of
    nondifferentiability at 0."""
    x += 1e-16
    norm = jnp.linalg.norm(x, axis=axis)
    return norm


def energy(X_true, X_ensemble):
    """
    Compute the energy score for ensemble forecasts.

    Parameters
    ----------
    X_true : jax array
        True values. Shape = batch_size + event_shape.
    X_ensemble : jax array
        Ensemble samples. Shape = sample_size + batch_size + event_shape.

    Returns
    -------
    jax array
        Energy score averaged over batch.

    """
    X_true = X_true.reshape((X_true.shape[0], -1))  # b + e
    X_ensemble = X_ensemble.reshape(X_ensemble.shape[:2] + (-1, ))  # s + b + e
    return (safe_norm(X_true[None] - X_ensemble, axis=-1).mean(axis=0)
            - 0.5 * safe_norm(X_ensemble[:, None] - X_ensemble[None],
                              axis=-1).mean(axis=(0, 1))
            * (X_ensemble.shape[0] / (X_ensemble.shape[0] - 1)))


def online_energy_score(X_true, X_ensemble):
    """
    Compute the energy score for ensemble forecasts.

    Same as energy() but vectorises over a length dimension, and then averages.


    Parameters
    ----------
    X_true : jax array
        True values. Shape = batch_size + length + event_shape.
    X_ensemble : jax array
        Ensemble samples. Shape = sample_size + batch_size + length + event_shape  # noqa

    Returns
    -------
    jax array
        Energy score.

    """
    X_true = X_true.reshape(X_true.shape[:2] + (-1, ))  # b + l + e
    X_ensemble = X_ensemble.reshape(X_ensemble.shape[:3] + (-1, ))  # s + b + l + e  # noqa
    return (safe_norm(X_true[None] - X_ensemble, axis=-1).mean(axis=(0, 2))
            - 0.5 * safe_norm(X_ensemble[:, None] - X_ensemble[None],
                              axis=-1).mean(axis=(0, 1, 3))
            * (X_ensemble.shape[0] / (X_ensemble.shape[0] - 1)))


def online_l2(X_true, X_ensemble):
    """
    Compute the mean l2 error for ensemble forecasts.

    Parameters
    ----------
    X_true : jax array
        True values. Shape = batch_size + length + event_shape.
    X_ensemble : jax array
        Ensemble samples. Shape = sample_size + batch_size + length + event_shape  # noqa

    Returns
    -------
    jax array
        l2 error.

    """
    X_true = X_true.reshape(X_true.shape[:2] + (-1, ))  # b + l + e
    X_ensemble = X_ensemble.reshape(X_ensemble.shape[:3] + (-1, ))  # s + b + l + e  # noqa
    return safe_norm(X_true[None] - X_ensemble, axis=-1).mean(axis=(0, 2))
