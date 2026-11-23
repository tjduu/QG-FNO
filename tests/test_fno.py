import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.analysis.scores import online_energy_score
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


def build_model(in_channels=2, mixed_precision=False, local_kernel_size=0):
    return FNO2d(
        in_channels,
        width=12,
        modes_x=16,
        modes_y=16,
        n_blocks=4,
        projection_width=32,
        local_kernel_size=local_kernel_size,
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
        "fno_local_kernel_size": 0,
    }
    assert CLOSURE_VARIANTS["deterministic_fno_local"] == {
        "dir_name": "deterministic_fno_local",
        "is_deterministic": True,
        "loss_fn": "l2",
        "architecture": "fno",
        "display_name": "Deterministic FNO + local 3x3",
        "fno_local_kernel_size": 3,
    }
    assert CLOSURE_VARIANTS["deterministic_fno_m28w7"] == {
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
    }
    assert CLOSURE_VARIANTS["deterministic_fno_m32w12"] == {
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
    }
    assert CLOSURE_VARIANTS["deterministic_fno_m16w24"] == {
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
    }
    assert CLOSURE_VARIANTS["deterministic_fno_m16w24_fp32"] == {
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
    }
    assert CLOSURE_VARIANTS["stochastic_fno"]["loss_fn"] == "energy"
    assert not CLOSURE_VARIANTS["stochastic_fno"]["is_deterministic"]
    assert CLOSURE_VARIANTS["stochastic_fno_m16w24"] == {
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
    }
    assert CLOSURE_VARIANTS["stochastic_fno_m16w24_fp32"] == {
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
    }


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
    assert deterministic.config()["local_kernel_size"] == 0
    assert deterministic.config()["last_fourier_block_activation"] is False
    assert deterministic.config()["coordinate_channels"] is False
    assert deterministic.blocks[0].spectral.weight_pos_real.dtype == jnp.float32


def test_m28w7_fno_parameter_count_and_config():
    config = CLOSURE_VARIANTS["deterministic_fno_m28w7"]
    model = FNO2d(
        2,
        width=config["fno_width"],
        modes_x=config["fno_modes_x"],
        modes_y=config["fno_modes_y"],
        n_blocks=config["fno_n_blocks"],
        projection_width=config["fno_projection_width"],
        local_kernel_size=config["fno_local_kernel_size"],
        mixed_precision=False,
        key=jax.random.PRNGKey(8),
    )

    assert real_parameter_count(model) == 615_223
    assert model.config()["architecture"] == "standard_fno2d"
    assert model.config()["width"] == 7
    assert model.config()["modes_x"] == 28
    assert model.config()["modes_y"] == 28
    assert model.config()["n_blocks"] == 4
    assert model.config()["local_kernel_size"] == 0


def test_matched_large_fno_parameter_counts_and_configs():
    expected = {
        "deterministic_fno_m32w12": (2_360_438, 12, 32),
        "deterministic_fno_m16w24": (2_362_634, 24, 16),
        "deterministic_fno_m16w24_fp32": (2_362_634, 24, 16),
    }
    inputs = jnp.ones((1, 2, 64, 64), dtype=jnp.float32)
    for variant, (parameter_count, width, modes) in expected.items():
        config = CLOSURE_VARIANTS[variant]
        model = FNO2d(
            2,
            width=config["fno_width"],
            modes_x=config["fno_modes_x"],
            modes_y=config["fno_modes_y"],
            n_blocks=config["fno_n_blocks"],
            projection_width=config["fno_projection_width"],
            local_kernel_size=config["fno_local_kernel_size"],
            mixed_precision=False,
            key=jax.random.PRNGKey(9),
        )

        assert real_parameter_count(model) == parameter_count
        assert model.config()["architecture"] == "standard_fno2d"
        assert model.config()["width"] == width
        assert model.config()["modes_x"] == modes
        assert model.config()["modes_y"] == modes
        assert model.config()["n_blocks"] == 4
        assert model.config()["local_kernel_size"] == 0
        outputs = apply_fno(model, inputs)
        assert outputs.shape == (1, 2, 64, 64)
        assert outputs.dtype == jnp.float32
        assert bool(jnp.isfinite(outputs).all())


def test_fp32_width24_is_a_precision_only_ablation():
    key = jax.random.PRNGKey(41)
    kwargs = dict(
        width=24,
        modes_x=16,
        modes_y=16,
        n_blocks=4,
        projection_width=32,
        local_kernel_size=0,
        key=key,
    )
    bf16_model = FNO2d(2, mixed_precision=True, **kwargs)
    fp32_model = FNO2d(2, mixed_precision=False, **kwargs)

    bf16_leaves = jax.tree.leaves(eqx.filter(bf16_model, eqx.is_array))
    fp32_leaves = jax.tree.leaves(eqx.filter(fp32_model, eqx.is_array))
    assert len(bf16_leaves) == len(fp32_leaves)
    for bf16_leaf, fp32_leaf in zip(bf16_leaves, fp32_leaves):
        np.testing.assert_array_equal(bf16_leaf, fp32_leaf)

    inputs = jnp.ones((1, 2, 64, 64), dtype=jnp.float32)
    fp32_jaxpr = str(jax.make_jaxpr(
        lambda values: apply_fno(fp32_model, values)
    )(inputs)).lower()
    bf16_jaxpr = str(jax.make_jaxpr(
        lambda values: apply_fno(bf16_model, values)
    )(inputs)).lower()
    assert "bf16" not in fp32_jaxpr and "bfloat16" not in fp32_jaxpr
    assert "bf16" in bf16_jaxpr or "bfloat16" in bf16_jaxpr
    assert fp32_model.config()["mixed_precision_pointwise"] is False
    assert fp32_model.config()["real_dtype"] == "float32"
    assert fp32_model.config()["complex_dtype"] == "complex64"


def test_width24_stochastic_fno_shape_and_parameter_count():
    config = CLOSURE_VARIANTS["stochastic_fno_m16w24_fp32"]
    model = FNO2d(
        4,
        width=config["fno_width"],
        modes_x=config["fno_modes_x"],
        modes_y=config["fno_modes_y"],
        n_blocks=config["fno_n_blocks"],
        projection_width=config["fno_projection_width"],
        local_kernel_size=config["fno_local_kernel_size"],
        mixed_precision=False,
        key=jax.random.PRNGKey(10),
    )
    inputs = jax.random.normal(jax.random.PRNGKey(11), (2, 4, 64, 64))
    outputs = apply_fno(model, inputs)

    assert real_parameter_count(model) == 2_362_682
    assert model.config()["in_channels"] == 4
    assert model.config()["width"] == 24
    assert model.config()["modes_x"] == 16
    assert model.config()["modes_y"] == 16
    assert outputs.shape == (2, 2, 64, 64)
    assert outputs.dtype == jnp.float32
    assert bool(jnp.isfinite(outputs).all())
    assert config["fno_mixed_precision"] is False
    assert model.config()["mixed_precision_pointwise"] is False


def test_local_branch_is_zero_initialised_trainable_and_size_matched():
    standard = build_model(2)
    local = build_model(2, local_kernel_size=3)
    inputs = jax.random.normal(jax.random.PRNGKey(21), (1, 2, 64, 64))

    np.testing.assert_array_equal(
        apply_fno(local, inputs), apply_fno(standard, inputs)
    )
    assert real_parameter_count(local) == 596_198
    assert local.config()["architecture"] == "fno2d_local3x3"
    assert local.config()["local_residual"] == "pointwise_1x1+periodic_3x3"
    assert local.config()["local_kernel_size"] == 3

    def loss(current_model):
        return jnp.mean(apply_fno(current_model, inputs) ** 2)

    _, grads = eqx.filter_value_and_grad(loss)(local)
    assert all(
        bool(jnp.linalg.norm(block.local.weight) > 0)
        for block in grads.blocks
    )


def test_local_fno_is_periodic_translation_equivariant():
    model = build_model(2, local_kernel_size=3)
    # Make the local branch nonzero so this tests periodic convolution rather
    # than only the unchanged standard-FNO path.
    model = eqx.tree_at(
        lambda item: item.blocks[0].local.weight,
        model,
        jnp.ones_like(model.blocks[0].local.weight) * 1e-3,
    )
    inputs = jax.random.normal(jax.random.PRNGKey(22), (1, 2, 64, 64))
    shift = (6, -9)
    expected = jnp.roll(apply_fno(model, inputs), shift, axis=(-2, -1))
    actual = apply_fno(
        model, jnp.roll(inputs, shift, axis=(-2, -1))
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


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
    assert metadata["real_dtype"] == "float32"
    assert metadata["complex_dtype"] == "complex64"
    assert metadata["spectral_precision"] == "complex64"


def test_fno_legacy_checkpoint_metadata_and_dtype_mismatch(tmp_path):
    model = build_model(2)
    checkpoint = tmp_path / "model_l1.eqx"
    config_path = tmp_path / "model_config.json"
    save_fno(model, checkpoint, variant="deterministic_fno")

    metadata = json.loads(config_path.read_text())
    metadata.pop("real_dtype")
    metadata.pop("complex_dtype")
    config_path.write_text(json.dumps(metadata))
    restored = load_fno(checkpoint, config_path)
    assert restored.config()["real_dtype"] == "float32"

    metadata["real_dtype"] = "float64"
    metadata["complex_dtype"] = "complex128"
    metadata["spectral_precision"] = "complex128"
    config_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Checkpoint uses float64"):
        load_fno(checkpoint, config_path)


def test_fno_rejects_invalid_modes_and_direct_batches():
    with pytest.raises(ValueError, match="modes must be positive"):
        FNO2d(
            2, width=3, modes_x=2, modes_y=0, n_blocks=1,
            projection_width=4, mixed_precision=False,
            key=jax.random.PRNGKey(42),
        )

    model = build_model(2)
    with pytest.raises(ValueError, match="use apply_fno for a batch"):
        model(jnp.ones((1, 2, 64, 64), dtype=jnp.float32))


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


def test_stochastic_fno_energy_score_gradient_through_short_qg_rollout():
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
        q = jnp.fft.irfft2(qh)
        eta = jax.random.normal(key, q.shape)
        inputs = jnp.concatenate((q, eta), axis=0)[None]
        tendency = apply_fno(params, inputs)[0] * 1e-12
        Mh = jnp.fft.rfft2(tendency).at[:, 0, 0].set(0.0) * m_filter
        return Mh, nontrain

    qg.param_func = param_func
    model = FNO2d(
        4,
        width=3,
        modes_x=2,
        modes_y=2,
        n_blocks=1,
        projection_width=4,
        mixed_precision=False,
        key=jax.random.PRNGKey(31),
    )
    q = jax.random.normal(jax.random.PRNGKey(32), (2, 8, 8)) * 1e-7
    qh = jnp.fft.rfft2(q).at[:, 0, 0].set(0.0)

    def rollout_energy_loss(current_model):
        def member(member_key):
            zeros = jnp.zeros_like(qh)
            state = (
                qh, zeros, zeros, member_key, jnp.asarray(0), zeros,
                current_model, (), zeros, None, None,
            )
            _, result = qg.integrate(state, 2)
            return jnp.fft.irfft2(result[0])

        predictions = jax.vmap(member)(jax.random.split(
            jax.random.PRNGKey(33), 2
        ))
        predictions = predictions[:, None]
        truth = jnp.zeros_like(predictions[0])
        return online_energy_score(truth, predictions).mean()

    value, grads = eqx.filter_value_and_grad(rollout_energy_loss)(model)
    gradient_leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    assert bool(jnp.isfinite(value))
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in gradient_leaves)
    assert any(bool(jnp.any(leaf != 0)) for leaf in gradient_leaves)
