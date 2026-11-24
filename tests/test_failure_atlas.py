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
from scripts.eval.generate_failure_atlas_forecasts import parse_model_specs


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
