"""Core metrics for the pruned online-QG weather evaluation.

The functions in this module are deliberately NumPy-only.  They define the
fixed metrics used by ``scripts/eval/pruned_weather_evaluation.py`` and are
kept separate from file loading and plotting so their numerical behaviour is
easy to test.
"""

from __future__ import annotations

import numpy as np


BAND_NAMES = ("full", "low", "middle", "high")


def radial_scale_masks(n_y: int, n_x_rfft: int) -> dict[str, np.ndarray]:
    """Return fixed radial Fourier masks for an ``rfft2`` field.

    The radial wavenumber is normalized by the one-dimensional Nyquist
    wavenumber.  Low, middle, and high bands are split at 1/3 and 2/3 of that
    wavenumber.  The high band includes corner modes above the 1-D Nyquist;
    this is intentional because near-cutoff noise is one of the behaviours
    the evaluation is meant to expose.
    """
    if n_y < 2 or n_x_rfft < 2:
        raise ValueError("The spectral grid must contain at least two modes")

    n_x = 2 * (n_x_rfft - 1)
    ky = np.fft.fftfreq(n_y) * n_y
    kx = np.fft.rfftfreq(n_x) * n_x
    radial = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    normalized = radial / (min(n_x, n_y) / 2.0)

    masks = {
        "full": np.ones_like(normalized, dtype=bool),
        "low": normalized <= 1.0 / 3.0,
        "middle": (normalized > 1.0 / 3.0) & (normalized <= 2.0 / 3.0),
        "high": normalized > 2.0 / 3.0,
    }
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("One or more scale bands are empty")
    return masks


def layer_rms(reference: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Calculate one RMS normalization per layer from physical-space truth.

    ``reference`` must have a layer axis in position ``-3`` and spatial axes
    in the final two positions.  All other axes are treated as samples.
    """
    if reference.ndim < 3:
        raise ValueError("Reference must include layer and two spatial axes")
    reduce_axes = tuple(axis for axis in range(reference.ndim) if axis != reference.ndim - 3)
    rms = np.sqrt(np.mean(np.square(reference, dtype=np.float64), axis=reduce_axes))
    return np.maximum(rms, floor)


def normalized_energy_components(
    truth: np.ndarray,
    ensemble: np.ndarray,
    rms_by_layer: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return a dimensionless fair energy score at each lead time.

    Parameters
    ----------
    truth:
        Array shaped ``(time, layer, y, x)``.
    ensemble:
        Array shaped ``(member, time, layer, y, x)``. A deterministic forecast
        is represented by one member.
    rms_by_layer:
        Layer RMS values computed *only from the selection truth*.  Dividing by
        them prevents the naturally larger-amplitude layer or scale band from
        dominating checkpoint selection.

    Notes
    -----
    For an ensemble with at least two members, the dispersion term uses the
    finite-ensemble (off-diagonal) correction.  With one member the energy
    score reduces exactly to normalized root-mean-square field error.
    """
    truth = np.asarray(truth, dtype=np.float64)
    ensemble = np.asarray(ensemble, dtype=np.float64)
    rms_by_layer = np.asarray(rms_by_layer, dtype=np.float64)

    if truth.ndim != 4:
        raise ValueError(f"Expected truth with 4 dimensions, got {truth.shape}")
    if ensemble.ndim != 5:
        raise ValueError(
            f"Expected ensemble with 5 dimensions, got {ensemble.shape}"
        )
    if ensemble.shape[1:] != truth.shape:
        raise ValueError(
            f"Truth {truth.shape} and ensemble {ensemble.shape} do not align"
        )
    if rms_by_layer.shape != (truth.shape[1],):
        raise ValueError(
            f"Expected {truth.shape[1]} layer RMS values, got {rms_by_layer.shape}"
        )
    if np.any(~np.isfinite(ensemble)) or np.any(~np.isfinite(truth)):
        raise ValueError("Truth and forecast arrays must be finite")

    scale = rms_by_layer[None, :, None, None]
    truth_flat = (truth / scale).reshape((truth.shape[0], -1))
    ensemble_flat = (
        ensemble / rms_by_layer[None, None, :, None, None]
    ).reshape((ensemble.shape[0], ensemble.shape[1], -1))

    accuracy = np.sqrt(
        np.mean(np.square(ensemble_flat - truth_flat[None]), axis=-1)
    ).mean(axis=0)
    ensemble_mean_rmse = np.sqrt(
        np.mean(np.square(ensemble_flat.mean(axis=0) - truth_flat), axis=-1)
    )

    n_members, _, n_dimensions = ensemble_flat.shape
    if n_members == 1:
        dispersion = np.zeros_like(accuracy)
    else:
        squared_norms = np.sum(ensemble_flat * ensemble_flat, axis=-1).T
        gram = np.einsum(
            "mtd,ntd->tmn", ensemble_flat, ensemble_flat, optimize=True
        )
        squared_distances = (
            squared_norms[:, :, None]
            + squared_norms[:, None, :]
            - 2.0 * gram
        ) / n_dimensions
        member_index = np.arange(n_members)
        squared_distances[:, member_index, member_index] = 0.0
        pairwise_sum = np.sqrt(
            np.maximum(squared_distances, 0.0)
        ).sum(axis=(1, 2))
        dispersion = 0.5 * pairwise_sum / (
            n_members * (n_members - 1)
        )

    return {
        "score": accuracy - dispersion,
        "accuracy": accuracy,
        "dispersion": dispersion,
        "ensemble_mean_rmse": ensemble_mean_rmse,
    }


def circular_block_bootstrap_indices(
    n_cases: int,
    n_bootstrap: int,
    block_size: int,
    seed: int,
) -> np.ndarray:
    """Generate circular moving-block bootstrap indices for ordered cases."""
    if n_cases < 2:
        raise ValueError("At least two cases are required for uncertainty")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if not 1 <= block_size <= n_cases:
        raise ValueError("block_size must be between 1 and n_cases")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_cases / block_size))
    starts = rng.integers(0, n_cases, size=(n_bootstrap, n_blocks))
    offsets = np.arange(block_size)
    indices = (starts[..., None] + offsets) % n_cases
    return indices.reshape(n_bootstrap, -1)[:, :n_cases]


def bootstrap_mean_interval(
    values: np.ndarray,
    bootstrap_indices: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return a percentile interval for the mean using shared case indices."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size != bootstrap_indices.shape[1]:
        raise ValueError("Values and bootstrap indices do not align")
    alpha = (1.0 - confidence) / 2.0
    means = values[bootstrap_indices].mean(axis=1)
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)
