"""Configuration paths for data, models, and figures.

Uses environment variables if set, otherwise defaults to subdirectories
relative to the repository root.
"""

from pathlib import Path
import os

# Repository root
REPO_ROOT = Path(__file__).parent.resolve()

# Data directory
DATA_DIR = Path(os.environ.get("QG_DATA_DIR", REPO_ROOT / "data"))

# Model directory
MODEL_DIR = Path(os.environ.get("QG_MODEL_DIR", REPO_ROOT / "models"))

# Figure directory
FIGURE_DIR = Path(os.environ.get("QG_FIGURE_DIR", REPO_ROOT / "figures"))
