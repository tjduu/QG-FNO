"""Unified model configuration for the pipeline.

Defines the closure variants used throughout the codebase:
- no_closure: baseline (no neural network closure)
- deterministic: deterministic Markovian closure
- stochastic: stochastic Markovian closure
- deterministic_fno: deterministic standard Fourier neural operator
- deterministic_fno_local: deterministic FNO with a periodic local branch
- deterministic_fno_m28w7: deterministic standard FNO with 28 modes and width 7
- deterministic_fno_m32w12: deterministic standard FNO with 32 modes and width 12
- deterministic_fno_m16w24: deterministic standard FNO with 16 modes and width 24
- deterministic_fno_m16w24_fp32: FP32 deterministic FNO with 16 modes and width 24
- stochastic_fno: stochastic standard Fourier neural operator
- stochastic_fno_m16w24: stochastic standard FNO with 16 modes and width 24
- stochastic_fno_m16w24_fp32: FP32 stochastic FNO with 16 modes and width 24
"""

# Model configurations: (directory_name, is_deterministic, loss_function)
CLOSURE_VARIANTS = {
    "no_closure": {
        "dir_name": "no_closure",
        "is_deterministic": True,
        "loss_fn": None,  # No training needed for baseline
        "architecture": None,
        "display_name": "No closure",
    },
    "deterministic": {
        "dir_name": "deterministic",
        "is_deterministic": True,
        "loss_fn": "l2",  # L2 loss for deterministic closure
        "architecture": "cnn",
        "display_name": "Deterministic",
    },
    "stochastic": {
        "dir_name": "stochastic",
        "is_deterministic": False,
        "loss_fn": "energy",  # Energy loss for stochastic
        "architecture": "cnn",
        "display_name": "Stochastic",
    },
    "deterministic_fno": {
        "dir_name": "deterministic_fno",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO",
        "fno_local_kernel_size": 0,
    },
    "deterministic_fno_local": {
        "dir_name": "deterministic_fno_local",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO + local 3x3",
        "fno_local_kernel_size": 3,
    },
    "deterministic_fno_m28w7": {
        "dir_name": "deterministic_fno_m28w7",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO (28 modes, width 7)",
        "fno_width": 7,
        "fno_modes_x": 28,
        "fno_modes_y": 28,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
    },
    "deterministic_fno_m32w12": {
        "dir_name": "deterministic_fno_m32w12",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO (32 modes, width 12)",
        "fno_width": 12,
        "fno_modes_x": 32,
        "fno_modes_y": 32,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
    },
    "deterministic_fno_m16w24": {
        "dir_name": "deterministic_fno_m16w24",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO (16 modes, width 24)",
        "fno_width": 24,
        "fno_modes_x": 16,
        "fno_modes_y": 16,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
    },
    "deterministic_fno_m16w24_fp32": {
        "dir_name": "deterministic_fno_m16w24_fp32",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO (16 modes, width 24, FP32)",
        "fno_width": 24,
        "fno_modes_x": 16,
        "fno_modes_y": 16,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
        "fno_mixed_precision": False,
    },
    "stochastic_fno": {
        "dir_name": "stochastic_fno",
        "is_deterministic": False,
        "loss_fn": "energy",
        "architecture": "fno",
        "display_name": "Stochastic FNO",
        "fno_local_kernel_size": 0,
    },
    "stochastic_fno_m16w24": {
        "dir_name": "stochastic_fno_m16w24",
        "is_deterministic": False,
        "loss_fn": "energy",
        "architecture": "fno",
        "display_name": "Stochastic FNO (16 modes, width 24)",
        "fno_width": 24,
        "fno_modes_x": 16,
        "fno_modes_y": 16,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
    },
    "stochastic_fno_m16w24_fp32": {
        "dir_name": "stochastic_fno_m16w24_fp32",
        "is_deterministic": False,
        "loss_fn": "energy",
        "architecture": "fno",
        "display_name": "Stochastic FNO (16 modes, width 24, FP32)",
        "fno_width": 24,
        "fno_modes_x": 16,
        "fno_modes_y": 16,
        "fno_n_blocks": 4,
        "fno_projection_width": 32,
        "fno_local_kernel_size": 0,
        "fno_mixed_precision": False,
    },
}

# Lists for convenient iteration
CLOSURE_NAMES = list(CLOSURE_VARIANTS.keys())
CLOSURE_DISPLAY_NAMES = [CLOSURE_VARIANTS[c]
                         ["display_name"] for c in CLOSURE_NAMES]
CLOSURE_DIR_NAMES = [CLOSURE_VARIANTS[c]["dir_name"] for c in CLOSURE_NAMES]
