import numpy as np
import pytest

from qg_closure.analysis.failure_atlas import (
    field_skill,
    first_nonfinite_day,
    radial_coordinates,
    radial_masks,
    shell_sums,
    sustained_first_day,
)
from scripts.eval.deterministic_failure_atlas import (
    MODEL_COLOURS,
    MODEL_LABELS,
    configure_model_styles,
)
from scripts.eval.generate_failure_atlas_forecasts import (
    make_member_keys,
    matched_deterministic_input_noise,
    parse_model_specs,
    validate_existing,
)


def test_sustained_first_day_rejects_isolated_crossing():
    condition = np.array([False, True, False, True, True, True, False])
    assert sustained_first_day(condition, consecutive=3) == 3
    assert sustained_first_day(condition, consecutive=4) is None


def test_first_nonfinite_day_uses_time_axis():
    values = np.ones((5, 2, 3))
    values[3, 1, 2] = np.nan
    assert first_nonfinite_day(values) == 3
    assert first_nonfinite_day(np.ones_like(values)) is None


def test_field_skill_distinguishes_pattern_and_amplitude():
    truth = np.arange(32, dtype=float).reshape(2, 2, 2, 4)
    forecast = 2.0 * truth
    normalization = np.sqrt(np.mean(truth ** 2, axis=(0, 2, 3)))
    nrmse, correlation, amplitude = field_skill(
        truth, forecast, normalization, spatial_axes=(2, 3)
    )
    np.testing.assert_allclose(correlation, 1.0)
    np.testing.assert_allclose(amplitude, 2.0)
    assert np.all(nrmse > 0)


def test_radial_masks_partition_nonzero_modes():
    masks = radial_masks(64, 33)
    assert masks["full"].shape == (64, 33)
    assert all(mask.any() for mask in masks.values())
    np.testing.assert_array_equal(
        masks["low"] | masks["middle"] | masks["high"], masks["full"]
    )
    assert not np.any(masks["low"] & masks["middle"])


def test_shell_sums_preserve_weighted_total():
    _, shell, weight = radial_coordinates(8, 5)
    values = np.ones((2, 8, 5))
    summed = shell_sums(values, shell, weight)
    np.testing.assert_allclose(summed.sum(axis=-1), weight.sum())


def test_shell_sums_support_complex_cross_spectra():
    _, shell, weight = radial_coordinates(8, 5)
    values = np.full((2, 8, 5), 1.0 + 2.0j)
    summed = shell_sums(values, shell, weight)
    expected = (1.0 + 2.0j) * weight.sum()
    np.testing.assert_allclose(summed.sum(axis=-1), expected)


def test_model_registry_prepends_control_and_preserves_order(tmp_path):
    cnn = tmp_path / "cnn"
    fno = tmp_path / "fno"
    cnn.mkdir()
    fno.mkdir()
    specs = parse_model_specs(
        [
            ("cnn", "cnn", "deterministic", str(cnn)),
            ("new_fno", "fno", "stochastic_fno_new", str(fno)),
        ]
    )
    assert [item[0] for item in specs] == ["no_closure", "cnn", "new_fno"]
    assert specs[2][3] == fno.resolve()
    assert specs[1][4] is False
    assert specs[2][4] is True


@pytest.mark.parametrize(
    "specs",
    [
        [("no_closure", "cnn", "deterministic", ".")],
        [("Bad-Name", "fno", "variant", ".")],
        [("model", "transformer", "variant", ".")],
    ],
)
def test_model_registry_rejects_invalid_definitions(specs):
    with pytest.raises(ValueError):
        parse_model_specs(specs)


def test_dynamic_model_styles_support_new_trials():
    configure_model_styles(["no_closure", "cnn", "new_precision_fno"])
    assert MODEL_LABELS["cnn"] == "CNN"
    assert MODEL_LABELS["new_precision_fno"] == "New Precision Fno"
    assert set(MODEL_COLOURS) == {"no_closure", "cnn", "new_precision_fno"}


def test_dynamic_model_styles_require_control_first():
    with pytest.raises(ValueError, match="first model"):
        configure_model_styles(["cnn", "no_closure"])


def test_deterministic_ensemble_keys_match_across_models_and_stochastic_default():
    jax = pytest.importorskip("jax")
    common = dict(
        member_count=20,
        is_stochastic=False,
        deterministic_ensemble=True,
        deterministic_noise_seed=1,
    )
    cnn_keys = make_member_keys(jax, case_index=3, **common)
    fno_keys = make_member_keys(jax, case_index=3, **common)
    other_case_keys = make_member_keys(jax, case_index=4, **common)
    stochastic_keys = make_member_keys(
        jax,
        20,
        is_stochastic=True,
        deterministic_ensemble=False,
        deterministic_noise_seed=99,
        case_index=3,
    )

    np.testing.assert_array_equal(cnn_keys, fno_keys)
    np.testing.assert_array_equal(cnn_keys, other_case_keys)
    np.testing.assert_array_equal(cnn_keys, stochastic_keys)
    assert len(np.unique(np.asarray(cnn_keys), axis=0)) == 20


def test_stochastic_member_keys_preserve_original_sequence():
    jax = pytest.importorskip("jax")
    keys = make_member_keys(
        jax,
        4,
        is_stochastic=True,
        deterministic_ensemble=False,
        deterministic_noise_seed=99,
        case_index=12,
    )
    expected = jax.random.split(jax.random.PRNGKey(1), 4)
    np.testing.assert_array_equal(keys, expected)


def test_deterministic_input_noise_is_exactly_reproducible():
    jax = pytest.importorskip("jax")
    key = jax.random.PRNGKey(42)
    cnn_noise = matched_deterministic_input_noise(
        jax, key, (2, 8, 8), jax.numpy.float32
    )
    fno_noise = matched_deterministic_input_noise(
        jax, key, (2, 8, 8), jax.numpy.float32
    )
    np.testing.assert_array_equal(cnn_noise, fno_noise)
    np.testing.assert_array_equal(
        cnn_noise,
        jax.random.normal(key, (2, 8, 8), dtype=jax.numpy.float32),
    )


def test_existing_forecast_validation_checks_shape_and_dtype(tmp_path):
    path = tmp_path / "qh_0.npy"
    np.save(path, np.zeros((20, 2, 2), dtype=np.complex64))
    assert validate_existing(path, (20, 2, 2), np.dtype(np.complex64))
    assert not validate_existing(path, (1, 2, 2), np.dtype(np.complex64))
    assert not validate_existing(path, (20, 2, 2), np.dtype(np.complex128))
