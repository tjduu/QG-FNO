"""Skill scores for forecasts (NumPy version).

This is a NumPy implementation of the scoring functions in scores.py.
Use this module for evaluation scripts that work with NumPy arrays.
"""

import numpy as np


def safe_norm(x, axis=None):
    """Adds an epsilon to np.linalg.norm to avoid the issue of
    nondifferentiability at 0."""
    x = x + 1e-16
    norm = np.linalg.norm(x, axis=axis)
    return norm


def energy(X_true, X_ensemble):
    """
    Compute the energy score for ensemble forecasts.

    Parameters
    ----------
    X_true : np.ndarray
        True values. Shape = batch_size + event_shape.
    X_ensemble : np.ndarray
        Ensemble samples. Shape = sample_size + batch_size + event_shape.

    Returns
    -------
    np.ndarray
        Energy score averaged over batch.

    """
    X_true = X_true.reshape((X_true.shape[0], -1))  # b + e
    X_ensemble = X_ensemble.reshape(X_ensemble.shape[:2] + (-1, ))  # s + b + e
    return (safe_norm(X_true[None] - X_ensemble, axis=-1).mean(axis=0)
            - 0.5 * safe_norm(X_ensemble[:, None] - X_ensemble[None],
                              axis=-1).mean(axis=(0, 1))
            * (X_ensemble.shape[0] / (X_ensemble.shape[0] - 1)))


def l2(X_true, X_ensemble):
    """
    Compute the L2 (mean squared error) for deterministic forecasts.

    Parameters
    ----------
    X_true : np.ndarray
        True values. Shape = batch_size + event_shape.
    X_ensemble : np.ndarray
        Predicted values (for deterministic, just 1 sample). 
        Shape = batch_size + event_shape.

    Returns
    -------
    np.ndarray
        L2 error per batch item. Shape = (batch_size,).

    """
    X_true = X_true.reshape((X_true.shape[0], -1))  # b + e
    X_ensemble = X_ensemble.reshape((X_ensemble.shape[0], -1))  # b + e
    return safe_norm(X_true - X_ensemble, axis=-1)
