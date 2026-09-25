"""Unified model configuration for the pipeline.

Defines the three closure variants used throughout the codebase:
- no_closure: baseline (no neural network closure)
- deterministic: deterministic Markovian closure
- stochastic: stochastic Markovian closure
"""

# Model configurations: (directory_name, is_deterministic, loss_function)
CLOSURE_VARIANTS = {
    "no_closure": {
        "dir_name": "no_closure",
        "is_deterministic": True,
        "loss_fn": None,  # No training needed for baseline
        "display_name": "No closure",
    },
    "deterministic": {
        "dir_name": "deterministic",
        "is_deterministic": True,
        "loss_fn": "l2",  # L2 loss for deterministic closure
        "display_name": "Deterministic",
    },
    "stochastic": {
        "dir_name": "stochastic",
        "is_deterministic": False,
        "loss_fn": "energy",  # Energy loss for stochastic
        "display_name": "Stochastic",
    },
}

# Lists for convenient iteration
CLOSURE_NAMES = list(CLOSURE_VARIANTS.keys())
CLOSURE_DISPLAY_NAMES = [CLOSURE_VARIANTS[c]
                         ["display_name"] for c in CLOSURE_NAMES]
CLOSURE_DIR_NAMES = [CLOSURE_VARIANTS[c]["dir_name"] for c in CLOSURE_NAMES]
