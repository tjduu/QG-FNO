import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.core.grid import Grid
from qg_closure.core.mechanisms import QGDynamicsWithFourierSmoothing, SpectralFilter
from qg_closure.core.model import Model
from qg_closure.core.timesteppers import AB3
from qg_closure.ml.fno import (
    FNO2d,
    apply_fno,
    load_fno,
    real_parameter_count,
    save_fno,
)


def build_model(in_channels=2, mixed_precision=False):
    return FNO2d(
        in_channels,
        width=12,
        modes_x=16,
        modes_y=16,
        n_blocks=4,
        projection_width=32,
        mixed_precision=mixed_precision,
        key=jax.random.PRNGKey(7),
    )


def test_fno_variants_are_registered():
    assert CLOSURE_VARIANTS["deterministic_fno"] == {
        "dir_name": "deterministic_fno",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO",
    }
    assert CLOSURE_VARIANTS["stochastic_fno"]["loss_fn"] == "energy"
    assert not CLOSURE_VARIANTS["stochastic_fno"]["is_deterministic"]


def test_fno_shape_dtype_parameter_count_and_config():
    deterministic = build_model(2)
    stochastic = build_model(4)
    inputs = jnp.ones((2, 2, 64, 64), dtype=jnp.float32)
    outputs = apply_fno(deterministic, inputs)

    assert outputs.shape == (2, 2, 64, 64)
    assert outputs.dtype == jnp.float32
    assert bool(jnp.isfinite(outputs).all())
    assert real_parameter_count(deterministic) == 590_966
    assert real_parameter_count(stochastic) == 590_990
    assert deterministic.config()["local_residual"] == "pointwise_1x1"
    assert deterministic.config()["last_fourier_block_activation"] is False
    assert deterministic.config()["coordinate_channels"] is False
    assert deterministic.blocks[0].spectral.weight_pos_real.dtype == jnp.float32


def test_fno_is_periodic_translation_equivariant():
    model = build_model(2)
    inputs = jax.random.normal(jax.random.PRNGKey(9), (1, 2, 64, 64))
    shift = (5, -7)
    shifted_inputs = jnp.roll(inputs, shift, axis=(-2, -1))
    expected = jnp.roll(apply_fno(model, inputs), shift, axis=(-2, -1))
    actual = apply_fno(model, shifted_inputs)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


def test_fno_gradients_are_finite():
    model = FNO2d(
        2,
        width=3,
        modes_x=2,
        modes_y=2,
        n_blocks=1,
        projection_width=4,
        mixed_precision=False,
        key=jax.random.PRNGKey(3),
    )
    inputs = jax.random.normal(jax.random.PRNGKey(4), (1, 2, 8, 8))

    def loss(current_model):
        return jnp.mean(apply_fno(current_model, inputs) ** 2)

    value, grads = eqx.filter_value_and_grad(loss)(model)
    assert bool(jnp.isfinite(value))
    assert all(
        bool(jnp.isfinite(leaf).all())
        for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    )


def test_fno_checkpoint_round_trip(tmp_path):
    model = build_model(2)
    checkpoint = tmp_path / "model_l1.eqx"
    save_fno(model, checkpoint, variant="deterministic_fno")
    restored = load_fno(checkpoint)
    inputs = jax.random.normal(jax.random.PRNGKey(5), (1, 2, 64, 64))

    np.testing.assert_array_equal(
        apply_fno(restored, inputs), apply_fno(model, inputs)
    )
    metadata = json.loads((tmp_path / "model_config.json").read_text())
    assert metadata["variant"] == "deterministic_fno"
    assert metadata["spectral_precision"] == "complex64"


def test_fno_gradient_through_short_qg_rollout():
    grid = Grid(
        8, L_x=1e6, L_y=1e6, r_d=15000.0, H_1=500.0, H_2=5000.0
    )
    dt = 7200.0
    dynamics = QGDynamicsWithFourierSmoothing(
        grid, dt, U_1=0.025, beta=1e-11, gamma=7e-8
    )
    qg = Model(
        grid,
        {"QG": dynamics, "spectral_filter": SpectralFilter(grid)},
        AB3(dt),
    )
    m_filter = ((grid.wv / grid.wv[4, 4]) ** 2)[None]

    def param_func(params, nontrain, qh, Mh, Rh, key):
        inputs = jnp.fft.irfft2(qh)[None]
        tendency = apply_fno(params, inputs)[0] * 1e-12
        Mh = jnp.fft.rfft2(tendency).at[:, 0, 0].set(0.0) * m_filter
        return Mh, nontrain

    qg.param_func = param_func
    model = FNO2d(
        2,
        width=3,
        modes_x=2,
        modes_y=2,
        n_blocks=1,
        projection_width=4,
        mixed_precision=False,
        key=jax.random.PRNGKey(11),
    )
    q = jax.random.normal(jax.random.PRNGKey(12), (2, 8, 8)) * 1e-7
    qh = jnp.fft.rfft2(q).at[:, 0, 0].set(0.0)
    normalization = jnp.sqrt(jnp.mean(jnp.abs(qh) ** 2))

    def rollout_loss(current_model):
        zeros = jnp.zeros_like(qh)
        state = (
            qh, zeros, zeros, jax.random.PRNGKey(13), jnp.asarray(0), zeros,
            current_model, (), zeros, None, None,
        )
        final, _ = qg.integrate(state, 2)
        return jnp.mean(jnp.abs(final[0] / normalization) ** 2)

    value, grads = eqx.filter_value_and_grad(rollout_loss)(model)
    gradient_leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    assert bool(jnp.isfinite(value))
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in gradient_leaves)
    assert any(bool(jnp.any(leaf != 0)) for leaf in gradient_leaves)
