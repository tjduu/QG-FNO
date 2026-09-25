"""Shared pipeline configuration and constants.

Centralizes duplicated parameters across evaluation scripts to ensure consistency.
"""

import numpy as np

# ============================================================================
# Window Length Configuration
# ============================================================================
WINDOW_LENGTHS = np.concatenate((
    np.array([1]),  # 2 hours
    np.array([1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52,
              56, 60, 64, 68, 72, 76, 78, 82, 86, 90, 92, 96, 100]) * 12  # 1-100 days
))
"""Window lengths: [1, 12, 24, ..., 1200] coarse timesteps = [2 hrs, 1, 2, ..., 100 days]"""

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

LEAD_N = 30 * 12
"""Lead time for weather runs: 30 days (360 coarse timesteps)"""

DATA_DURATION_YEARS = 100
"""Duration of training and validation data generation in years"""

LONG_RUN_SAMPLE_INTERVAL = 30 * 12
"""Output interval for long runs: every 30 days (360 coarse timesteps)"""

LONG_RUN_YEARS = 100
"""Duration of long validation runs in years"""

N_WEATHERS = 50
"""Number of independent weather simulations per closure/length"""

N_SAMPLES = 20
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
