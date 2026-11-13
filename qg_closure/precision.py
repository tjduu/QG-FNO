"""Central precision policy for QG simulations and neural closures.

The fast default targets NVIDIA GPUs: the QG solver uses float32/complex64,
while neural layers may compute in bfloat16 with float32 variables.  The
original float64 behaviour remains available for numerical reference runs.
"""

import os

import jax
import numpy as np


ENABLE_X64 = os.environ.get("QG_ENABLE_X64", "0") == "1"
MIXED_PRECISION = (
    os.environ.get("QG_MIXED_PRECISION", "1") == "1" and not ENABLE_X64
)

jax.config.update("jax_enable_x64", ENABLE_X64)
jnp = jax.numpy

REAL_DTYPE = jnp.float64 if ENABLE_X64 else jnp.float32
COMPLEX_DTYPE = jnp.complex128 if ENABLE_X64 else jnp.complex64
NP_REAL_DTYPE = np.float64 if ENABLE_X64 else np.float32
NP_COMPLEX_DTYPE = np.complex128 if ENABLE_X64 else np.complex64


def configure_keras_precision(keras_module):
    """Apply a Keras policy compatible with the QG precision settings.

    In mixed mode, Keras keeps variables in float32 and uses bfloat16 for
    layer computation.  QG code explicitly casts the learned closure back to
    float32 before it enters the spectral solver.
    """

    if ENABLE_X64:
        keras_module.backend.set_floatx("float64")
        keras_module.mixed_precision.set_global_policy("float64")
    elif MIXED_PRECISION:
        keras_module.backend.set_floatx("float32")
        keras_module.mixed_precision.set_global_policy("mixed_bfloat16")
    else:
        keras_module.backend.set_floatx("float32")
        keras_module.mixed_precision.set_global_policy("float32")
