"""Equinox implementation of the standard two-dimensional FNO.

The model operates on one channels-first sample at a time.  Batches are
handled by :func:`apply_fno` using ``jax.vmap``.  Fourier transforms and
spectral products always use float32/complex64 in the optimized setup; mixed
precision is restricted to the real-valued pointwise maps.
"""

from __future__ import annotations

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from qg_closure.precision import MIXED_PRECISION, REAL_DTYPE


def _glorot(key, out_channels, in_channels, *spatial_shape):
    limit = jnp.sqrt(6.0 / (in_channels + out_channels))
    shape = (out_channels, in_channels) + spatial_shape
    return jax.random.uniform(
        key, shape, minval=-limit, maxval=limit, dtype=REAL_DTYPE
    )


class PointwiseLinear(eqx.Module):
    """A learned 1x1 channel map, as used by the standard FNO residual."""

    weight: jax.Array
    bias: jax.Array
    mixed_precision: bool = eqx.field(static=True)

    def __init__(self, in_channels, out_channels, *, key, mixed_precision):
        self.weight = _glorot(key, out_channels, in_channels)
        self.bias = jnp.zeros((out_channels, 1, 1), dtype=REAL_DTYPE)
        self.mixed_precision = bool(mixed_precision)

    def __call__(self, x):
        if self.mixed_precision:
            value = jnp.einsum(
                "oi,ihw->ohw",
                self.weight.astype(jnp.bfloat16),
                x.astype(jnp.bfloat16),
            )
            return value.astype(REAL_DTYPE) + self.bias
        return jnp.einsum("oi,ihw->ohw", self.weight, x) + self.bias


class PeriodicConv2d(eqx.Module):
    """FP32 periodic spatial convolution for the local FNO branch.

    The weights start at zero so the augmented model initially has exactly the
    same forward map as the standard FNO. Gradients can immediately train the
    branch without changing the spectral or pointwise initialization.
    """

    weight: jax.Array
    bias: jax.Array
    kernel_size: int = eqx.field(static=True)

    def __init__(self, channels, kernel_size=3):
        if kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("PeriodicConv2d requires a positive odd kernel")
        self.weight = jnp.zeros(
            (channels, channels, kernel_size, kernel_size), dtype=REAL_DTYPE
        )
        self.bias = jnp.zeros((channels, 1, 1), dtype=REAL_DTYPE)
        self.kernel_size = int(kernel_size)

    def __call__(self, x):
        pad = self.kernel_size // 2
        padded = jnp.pad(
            x.astype(REAL_DTYPE),
            ((0, 0), (pad, pad), (pad, pad)),
            mode="wrap",
        )
        value = jax.lax.conv_general_dilated(
            padded[None],
            self.weight,
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )[0]
        return value + self.bias


class SpectralConv2d(eqx.Module):
    """Dense Fourier operator over positive and negative meridional modes.

    The learned complex coefficients are stored as separate float arrays. This
    keeps optimizer state real while the assembled spectral multiplication is
    explicitly complex64 (or complex128 in reference x64 runs).
    """

    weight_pos_real: jax.Array
    weight_pos_imag: jax.Array
    weight_neg_real: jax.Array
    weight_neg_imag: jax.Array
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    modes_x: int = eqx.field(static=True)
    modes_y: int = eqx.field(static=True)

    def __init__(
        self, in_channels, out_channels, modes_x, modes_y, *, key
    ):
        if modes_x < 1 or modes_y < 1:
            raise ValueError("SpectralConv2d modes must be positive")
        keys = jax.random.split(key, 4)
        # Divide by sqrt(2) because each complex coefficient has two learned
        # real components.
        scale = jnp.asarray(1.0 / jnp.sqrt(2.0), dtype=REAL_DTYPE)
        shape = (modes_y, modes_x)
        self.weight_pos_real = scale * _glorot(
            keys[0], out_channels, in_channels, *shape
        )
        self.weight_pos_imag = scale * _glorot(
            keys[1], out_channels, in_channels, *shape
        )
        self.weight_neg_real = scale * _glorot(
            keys[2], out_channels, in_channels, *shape
        )
        self.weight_neg_imag = scale * _glorot(
            keys[3], out_channels, in_channels, *shape
        )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)

    def __call__(self, x):
        if x.ndim != 3:
            raise ValueError(f"SpectralConv2d expects (channel,y,x), got {x.shape}")
        _, n_y, n_x = x.shape
        if self.modes_x > n_x // 2 + 1 or 2 * self.modes_y > n_y:
            raise ValueError(
                f"Requested modes ({self.modes_y}, {self.modes_x}) do not "
                f"fit spatial shape ({n_y}, {n_x})"
            )

        # Never send bfloat16 into the FFT or complex spectral multiplication.
        x_hat = jnp.fft.rfft2(x.astype(REAL_DTYPE))
        out_hat = jnp.zeros(
            (self.out_channels, n_y, n_x // 2 + 1), dtype=x_hat.dtype
        )
        weight_pos = (
            self.weight_pos_real.astype(REAL_DTYPE)
            + 1j * self.weight_pos_imag.astype(REAL_DTYPE)
        )
        weight_neg = (
            self.weight_neg_real.astype(REAL_DTYPE)
            + 1j * self.weight_neg_imag.astype(REAL_DTYPE)
        )
        positive = jnp.einsum(
            "oiyx,iyx->oyx",
            weight_pos,
            x_hat[:, : self.modes_y, : self.modes_x],
        )
        negative = jnp.einsum(
            "oiyx,iyx->oyx",
            weight_neg,
            x_hat[:, -self.modes_y :, : self.modes_x],
        )
        out_hat = out_hat.at[:, : self.modes_y, : self.modes_x].set(positive)
        out_hat = out_hat.at[:, -self.modes_y :, : self.modes_x].set(negative)
        return jnp.fft.irfft2(out_hat, s=(n_y, n_x)).astype(REAL_DTYPE)


class FourierBlock(eqx.Module):
    spectral: SpectralConv2d
    pointwise: PointwiseLinear
    local: PeriodicConv2d | None
    activate: bool = eqx.field(static=True)

    def __init__(
        self, width, modes_x, modes_y, *, key, mixed_precision, activate,
        local_kernel_size=0,
    ):
        spectral_key, pointwise_key = jax.random.split(key)
        self.spectral = SpectralConv2d(
            width, width, modes_x, modes_y, key=spectral_key
        )
        self.pointwise = PointwiseLinear(
            width, width, key=pointwise_key, mixed_precision=mixed_precision
        )
        self.local = (
            PeriodicConv2d(width, local_kernel_size)
            if local_kernel_size else None
        )
        self.activate = bool(activate)

    def __call__(self, x):
        block_input = x
        x = self.spectral(block_input) + self.pointwise(block_input)
        if self.local is not None:
            x = x + self.local(block_input)
        return jax.nn.gelu(x) if self.activate else x


class FNO2d(eqx.Module):
    """Standard FNO with dense spectral kernels and 1x1 residual maps."""

    lift: PointwiseLinear
    blocks: tuple[FourierBlock, ...]
    project_hidden: PointwiseLinear
    project_out: PointwiseLinear
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    modes_x: int = eqx.field(static=True)
    modes_y: int = eqx.field(static=True)
    n_blocks: int = eqx.field(static=True)
    projection_width: int = eqx.field(static=True)
    mixed_precision: bool = eqx.field(static=True)
    local_kernel_size: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels,
        out_channels=2,
        *,
        width=12,
        modes_x=16,
        modes_y=16,
        n_blocks=4,
        projection_width=32,
        local_kernel_size=0,
        mixed_precision=MIXED_PRECISION,
        key,
    ):
        if local_kernel_size not in (0, 3):
            raise ValueError("FNO2d local_kernel_size must be 0 or 3")
        keys = iter(jax.random.split(key, n_blocks + 3))
        self.lift = PointwiseLinear(
            in_channels, width, key=next(keys),
            mixed_precision=mixed_precision,
        )
        self.blocks = tuple(
            FourierBlock(
                width, modes_x, modes_y, key=next(keys),
                mixed_precision=mixed_precision,
                activate=index < n_blocks - 1,
                local_kernel_size=local_kernel_size,
            )
            for index in range(n_blocks)
        )
        self.project_hidden = PointwiseLinear(
            width, projection_width, key=next(keys),
            mixed_precision=mixed_precision,
        )
        self.project_out = PointwiseLinear(
            projection_width, out_channels, key=next(keys),
            mixed_precision=mixed_precision,
        )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.width = int(width)
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)
        self.n_blocks = int(n_blocks)
        self.projection_width = int(projection_width)
        self.mixed_precision = bool(mixed_precision)
        self.local_kernel_size = int(local_kernel_size)

    def __call__(self, x):
        if x.ndim != 3:
            raise ValueError(
                f"FNO2d expects one sample with shape (channel,y,x), got {x.shape}; "
                "use apply_fno for a batch"
            )
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        x = jax.nn.gelu(self.project_hidden(x))
        return self.project_out(x).astype(REAL_DTYPE)

    def config(self):
        real_dtype = jnp.dtype(self.lift.weight.dtype).name
        if real_dtype == "float64":
            complex_dtype = "complex128"
        elif real_dtype == "float32":
            complex_dtype = "complex64"
        else:
            raise TypeError(f"Unsupported stored FNO real dtype: {real_dtype}")
        return {
            "architecture": (
                "fno2d_local3x3"
                if self.local_kernel_size == 3 else "standard_fno2d"
            ),
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "width": self.width,
            "modes_x": self.modes_x,
            "modes_y": self.modes_y,
            "n_blocks": self.n_blocks,
            "projection_width": self.projection_width,
            "local_kernel_size": self.local_kernel_size,
            "mixed_precision_pointwise": self.mixed_precision,
            "real_dtype": real_dtype,
            "complex_dtype": complex_dtype,
            "spectral_precision": complex_dtype,
            "local_residual": (
                "pointwise_1x1+periodic_3x3"
                if self.local_kernel_size == 3 else "pointwise_1x1"
            ),
            "last_fourier_block_activation": False,
            "coordinate_channels": False,
        }


def apply_fno(model: FNO2d, inputs):
    """Apply an FNO to a channels-first batch."""
    if inputs.ndim != 4:
        raise ValueError(f"FNO batch must have shape (batch,c,y,x), got {inputs.shape}")
    return jax.vmap(model)(inputs)


def real_parameter_count(model):
    """Count independently optimized real scalar parameters."""
    leaves = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
    return int(sum(leaf.size * (2 if jnp.iscomplexobj(leaf) else 1) for leaf in leaves))


def zero_fno(model):
    """Zero all trainable arrays for the long-horizon memory probe."""
    return jax.tree.map(jnp.zeros_like, model)


def save_fno(model, checkpoint, *, variant=None):
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(checkpoint, model)
    metadata = model.config()
    metadata["real_parameter_count"] = real_parameter_count(model)
    if variant is not None:
        metadata["variant"] = variant
    config_path = checkpoint.parent / "model_config.json"
    config_path.write_text(json.dumps(metadata, indent=2) + "\n")


def load_fno(checkpoint, config_path=None):
    checkpoint = Path(checkpoint)
    if config_path is None:
        config_path = checkpoint.parent / "model_config.json"
    config = json.loads(Path(config_path).read_text())
    saved_real_dtype = config.get("real_dtype")
    if saved_real_dtype is None:
        saved_real_dtype = (
            "float64"
            if config.get("spectral_precision") == "complex128"
            else "float32"
        )
    current_real_dtype = jnp.dtype(REAL_DTYPE).name
    if saved_real_dtype != current_real_dtype:
        raise ValueError(
            f"Checkpoint uses {saved_real_dtype}, but the current precision "
            f"policy uses {current_real_dtype}. Set QG_ENABLE_X64 to match "
            "the checkpoint before importing qg_closure."
        )
    template = FNO2d(
        config["in_channels"],
        config["out_channels"],
        width=config["width"],
        modes_x=config["modes_x"],
        modes_y=config["modes_y"],
        n_blocks=config["n_blocks"],
        projection_width=config["projection_width"],
        local_kernel_size=config.get("local_kernel_size", 0),
        mixed_precision=config["mixed_precision_pointwise"],
        key=jax.random.PRNGKey(0),
    )
    return eqx.tree_deserialise_leaves(checkpoint, template)
