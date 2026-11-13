"""Shared pipeline configuration and constants.

Centralizes duplicated parameters across evaluation scripts to ensure consistency.
"""

import os

import numpy as np


def _env_int(name, default):
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _env_int_array(name, default):
    value = os.environ.get(name)
    if value is None:
        return np.asarray(default, dtype=int)
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise ValueError(f"{name} must contain positive comma-separated integers")
    return np.asarray(values, dtype=int)

# ============================================================================
# Window Length Configuration
# ============================================================================
WINDOW_LENGTHS = _env_int_array(
    "QG_WINDOW_LENGTHS", [1, 12, 24, 48, 96, 144, 216, 288, 360]
)
"""Weather-focused curriculum: 2 hours, then 1, 2, 4, 8, 12, 18, 24,
and 30 days.  The maximum training horizon now matches weather evaluation.
"""

# ============================================================================
# Grid and Coarsening Configuration
# ============================================================================
FINE_RESOLUTION = 1024
"""Fine resolution of training/validation data (nx=1024, ny=1024)"""

COARSE_RESOLUTION = 64
"""Coarse resolution for closure networks (nx=64, ny=64)"""

COARSE_FACTOR = FINE_RESOLUTION // COARSE_RESOLUTION  # 16
"""Coarsening factor (1 coarse grid point = 16x16 fine grid points).
Also used as sampling rate for data generation (every COARSE_FACTOR fine timesteps).
"""

# ============================================================================
# Sampling and Evaluation Configuration
# ============================================================================
FINE_DT_SECONDS = 450
"""Fine model timestep size in seconds"""

FINE_TIMESTEPS_PER_DAY = 24 * 60 * 60 // FINE_DT_SECONDS
"""Fine timesteps per calendar day (192 fine timesteps/day)"""

COARSE_TIMESTEPS_PER_DAY = 12
"""Coarse timesteps per day (12 coarse timesteps @ 2 hours each = 24 hours)"""

COARSE_DT_SECONDS = 24 * 60 * 60 // COARSE_TIMESTEPS_PER_DAY
"""Coarse model timestep size in seconds (7200 seconds = 2 hours)"""

DAYS_PER_YEAR = 365
"""Days per calendar year (for computing run lengths)"""

LEAD_N = _env_int("QG_WEATHER_LEAD_STEPS", 30 * 12)
"""Lead time for weather runs: 30 days (360 coarse timesteps)"""
if LEAD_N % COARSE_TIMESTEPS_PER_DAY != 0:
    raise ValueError(
        "QG_WEATHER_LEAD_STEPS must be divisible by "
        f"COARSE_TIMESTEPS_PER_DAY={COARSE_TIMESTEPS_PER_DAY}"
    )

DATA_DURATION_YEARS = 100
"""Duration of training and validation data generation in years"""

LONG_RUN_SAMPLE_INTERVAL = 30 * 12
"""Output interval for long runs: every 30 days (360 coarse timesteps)"""

LONG_RUN_YEARS = 100
"""Duration of long validation runs in years"""

N_WEATHERS = _env_int("QG_N_WEATHERS", 50)
"""Number of independent weather simulations per closure/length"""

N_SAMPLES = _env_int("QG_N_SAMPLES", 20)
"""Number of ensemble members per weather run (for stochastic closures)"""

RANDOM_SEED = 1
"""Default random seed for reproducible runs"""

# ============================================================================
# Model Parameters
# ============================================================================
FILTER_TYPE = "spectral"
"""Type of high-pass filter applied to closure inputs"""

# ============================================================================
# Physical Parameters (from quasi-geostrophic model)
# ============================================================================
U_1 = 0.025
"""Zonal mean flow (m/s)"""

L_X = 1e6
L_Y = 1e6
"""Domain size (m x m)"""

BETA = 1e-11
"""Beta-plane parameter (s^-1/m)"""

GAMMA = 7e-8
"""Friction parameter (s^-1)"""

H_1 = 500.0
"""Upper layer depth (m)"""
H_2 = 5000.0
"""Lower layer depth (m)"""
