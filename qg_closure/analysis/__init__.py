"""Analysis and diagnostic tools."""

from .scores import online_energy_score, online_l2
from .scores_np import energy, l2
from .diagnostics import spectral_variance
from .plots import low_pass_spatial_filter
from .colours import param_colours, param_markers, param_ls

__all__ = [
    "online_energy_score",
    "online_l2",
    "energy",
    "l2",
    "spectral_variance",
    "low_pass_spatial_filter",
    "param_colours",
    "param_markers",
    "param_ls",
]
