import numpy as np
from market_forecasting.metrics import lightgbm_weighted_zero_mean_r2, weighted_zero_mean_r2_np, weighted_mse_np


def test_perfect_and_zero_prediction_scores():
    y = np.array([1.0, -2.0, 3.0]); w = np.array([1.0, 2.0, 1.0])
    assert weighted_zero_mean_r2_np(y, y, w) == 1.0
    assert abs(weighted_zero_mean_r2_np(y, np.zeros_like(y), w)) < 1e-12


def test_weighted_mse():
    assert weighted_mse_np([1, 3], [0, 1], [1, 3]) == 13 / 4


def test_lightgbm_sklearn_metric_signature_with_weights():
    y = np.array([1.0, -2.0, 3.0])
    pred = np.array([1.0, -1.0, 2.0])
    weight = np.array([1.0, 2.0, 1.0])

    name, score, higher_is_better = lightgbm_weighted_zero_mean_r2(y, pred, weight)

    assert name == "weighted_zero_mean_r2"
    assert score == weighted_zero_mean_r2_np(y, pred, weight)
    assert higher_is_better is True
