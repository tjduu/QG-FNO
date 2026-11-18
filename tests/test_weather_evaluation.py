import unittest

import numpy as np

from qg_closure.analysis.weather_evaluation import (
    BAND_NAMES,
    bootstrap_mean_interval,
    circular_block_bootstrap_indices,
    layer_rms,
    normalized_energy_components,
    radial_scale_masks,
)


class WeatherEvaluationTests(unittest.TestCase):
    def test_scale_masks_partition_spectral_grid(self):
        masks = radial_scale_masks(64, 33)
        self.assertEqual(tuple(masks), BAND_NAMES)
        partition = masks["low"].astype(int)
        partition += masks["middle"].astype(int)
        partition += masks["high"].astype(int)
        np.testing.assert_array_equal(partition, np.ones((64, 33), dtype=int))

    def test_deterministic_score_is_normalized_rmse(self):
        truth = np.zeros((3, 2, 4, 4))
        forecast = np.ones((1, 3, 2, 4, 4))
        result = normalized_energy_components(truth, forecast, np.ones(2))
        np.testing.assert_allclose(result["score"], 1.0)
        np.testing.assert_allclose(result["accuracy"], 1.0)
        np.testing.assert_allclose(result["dispersion"], 0.0)
        np.testing.assert_allclose(result["ensemble_mean_rmse"], 1.0)

    def test_fair_score_rewards_useful_ensemble_spread(self):
        truth = np.zeros((1, 1, 2, 2))
        ensemble = np.asarray([
            np.full_like(truth, -1.0),
            np.full_like(truth, 1.0),
        ])
        result = normalized_energy_components(truth, ensemble, np.ones(1))
        np.testing.assert_allclose(result["accuracy"], 1.0)
        np.testing.assert_allclose(result["dispersion"], 1.0)
        np.testing.assert_allclose(result["score"], 0.0)
        np.testing.assert_allclose(result["ensemble_mean_rmse"], 0.0)

    def test_layer_rms_uses_all_axes_except_layer(self):
        reference = np.zeros((2, 3, 2, 4, 4))
        reference[..., 0, :, :] = 2.0
        reference[..., 1, :, :] = 4.0
        np.testing.assert_allclose(layer_rms(reference), [2.0, 4.0])

    def test_block_bootstrap_is_reproducible_and_valid(self):
        first = circular_block_bootstrap_indices(8, 20, 2, 7)
        second = circular_block_bootstrap_indices(8, 20, 2, 7)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (20, 8))
        self.assertTrue(np.all((first >= 0) & (first < 8)))
        low, high = bootstrap_mean_interval(np.arange(8.0), first)
        self.assertLessEqual(low, high)


if __name__ == "__main__":
    unittest.main()
