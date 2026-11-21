"""NumPy metrics for deterministic QG forecast-failure analysis."""

from __future__ import annotations

import numpy as np


FIELD_NAMES = ("q", "psi", "velocity")
BAND_NAMES = ("full", "low", "middle", "high")
LAYER_NAMES = ("upper", "lower")


def radial_coordinates(n_y: int, n_x_rfft: int):
    """Return radial wavenumber, integer shell, and rFFT multiplicity."""
    n_x = 2 * (n_x_rfft - 1)
    ky = np.fft.fftfreq(n_y) * n_y
    kx = np.fft.rfftfreq(n_x) * n_x
    radial = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    shell = np.rint(radial).astype(int)
    weight = np.full((n_y, n_x_rfft), 2.0, dtype=np.float64)
    weight[:, 0] = 1.0
    if n_x % 2 == 0:
        weight[:, -1] = 1.0
    return radial, shell, weight


def radial_masks(n_y: int, n_x_rfft: int):
    """Return full, large, intermediate, and near-cutoff masks."""
    radial, _, _ = radial_coordinates(n_y, n_x_rfft)
    nyquist = min(n_y, 2 * (n_x_rfft - 1)) / 2.0
    return {
        "full": np.ones_like(radial, dtype=bool),
        "low": radial <= nyquist / 3.0,
        "middle": (radial > nyquist / 3.0) & (radial <= 2.0 * nyquist / 3.0),
        "high": radial > 2.0 * nyquist / 3.0,
    }


def invert_qh(qh: np.ndarray, inversion_matrix: np.ndarray):
    """Invert two-layer PV to streamfunction in Fourier space."""
    return np.einsum("ijyx,...jyx->...iyx", inversion_matrix, qh, optimize=True)


def real_fields(qh, inversion_matrix, ikx, iky):
    """Return physical-space PV, streamfunction, and velocity components."""
    ph = invert_qh(qh, inversion_matrix)
    q = np.fft.irfft2(qh)
    psi = np.fft.irfft2(ph)
    u = np.fft.irfft2(-iky * ph)
    v = np.fft.irfft2(ikx * ph)
    velocity = np.stack((u, v), axis=-3)
    return q, psi, velocity, ph


def field_skill(truth, forecast, normalization, spatial_axes):
    """Return normalized RMSE, anomaly correlation, and amplitude ratio.

    The input is expected to have time and layer as its first two axes. Any
    component axis (for velocity) is included in ``spatial_axes``.
    """
    truth = np.asarray(truth, dtype=np.float64)
    forecast = np.asarray(forecast, dtype=np.float64)
    axes = tuple(spatial_axes)
    error_rms = np.sqrt(np.mean((forecast - truth) ** 2, axis=axes))
    scale = np.asarray(normalization, dtype=np.float64)[None, :]
    nrmse = error_rms / np.maximum(scale, 1e-30)

    truth_mean = np.mean(truth, axis=axes, keepdims=True)
    forecast_mean = np.mean(forecast, axis=axes, keepdims=True)
    truth_anomaly = truth - truth_mean
    forecast_anomaly = forecast - forecast_mean
    numerator = np.sum(truth_anomaly * forecast_anomaly, axis=axes)
    denominator = np.sqrt(
        np.sum(truth_anomaly ** 2, axis=axes)
        * np.sum(forecast_anomaly ** 2, axis=axes)
    )
    correlation = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )
    truth_rms = np.sqrt(np.mean(truth ** 2, axis=axes))
    forecast_rms = np.sqrt(np.mean(forecast ** 2, axis=axes))
    amplitude_ratio = np.divide(
        forecast_rms,
        truth_rms,
        out=np.full_like(forecast_rms, np.nan, dtype=np.float64),
        where=truth_rms > 0,
    )
    return nrmse, correlation, amplitude_ratio


def sustained_first_day(condition, consecutive=3):
    """First index starting ``consecutive`` true values, or ``None``."""
    condition = np.asarray(condition, dtype=bool)
    if condition.ndim != 1:
        raise ValueError("condition must be one-dimensional")
    if consecutive < 1:
        raise ValueError("consecutive must be positive")
    if condition.size < consecutive:
        return None
    run = np.convolve(
        condition.astype(np.int8), np.ones(consecutive, dtype=np.int8), mode="valid"
    )
    matches = np.flatnonzero(run == consecutive)
    return None if matches.size == 0 else int(matches[0])


def first_nonfinite_day(array):
    """Return the first time index containing NaN/Inf, or ``None``."""
    array = np.asarray(array)
    if array.ndim < 1:
        raise ValueError("array must contain a time axis")
    finite_by_time = np.isfinite(array).reshape(array.shape[0], -1).all(axis=1)
    failed = np.flatnonzero(~finite_by_time)
    return None if failed.size == 0 else int(failed[0])


def shell_sums(values, shell, weight, max_shell=None):
    """Sum spectral values into integer radial shells."""
    values = np.asarray(values)
    if values.shape[-2:] != shell.shape:
        raise ValueError("Spectral values and shell grid do not align")
    if max_shell is None:
        max_shell = int(shell.max())
    flat_shell = shell.ravel()
    flat_weight = weight.ravel()
    leading = values.shape[:-2]
    flat = values.reshape((-1, flat_shell.size))
    output = np.zeros((flat.shape[0], max_shell + 1), dtype=values.dtype)
    for index, row in enumerate(flat):
        weighted = row * flat_weight
        if np.iscomplexobj(weighted):
            output[index] = (
                np.bincount(
                    flat_shell,
                    weights=weighted.real,
                    minlength=max_shell + 1,
                )
                + 1j
                * np.bincount(
                    flat_shell,
                    weights=weighted.imag,
                    minlength=max_shell + 1,
                )
            )[: max_shell + 1]
        else:
            output[index] = np.bincount(
                flat_shell,
                weights=weighted,
                minlength=max_shell + 1,
            )[: max_shell + 1]
    return output.reshape(leading + (max_shell + 1,))
