from __future__ import annotations

import numpy as np
import pytest

from market_forecasting.fusion import fit_zero_intercept_wls
from market_forecasting.metrics import (
    lightgbm_weighted_zero_mean_r2,
    weighted_mse_np,
    weighted_mse_torch,
    weighted_zero_mean_r2_np,
    weighted_zero_mean_r2_torch,
)


def test_wzmr2_matches_manual_weighted_zero_baseline_formula():
    target = np.array([2.0, -1.0, 3.0, 0.5])
    prediction = np.array([1.0, -0.5, 2.0, 0.0])
    weight = np.array([1.0, 3.0, 0.5, 2.0])
    expected = 1.0 - np.sum(weight * (target - prediction) ** 2) / np.sum(weight * target**2)
    assert weighted_zero_mean_r2_np(target, prediction, weight) == pytest.approx(expected)


def test_perfect_prediction_and_zero_prediction_baseline():
    target = np.array([1.0, -2.0, 3.0])
    weight = np.array([1.0, 2.0, 1.0])
    assert weighted_zero_mean_r2_np(target, target, weight) == 1.0
    assert weighted_zero_mean_r2_np(target, np.zeros_like(target), weight) == pytest.approx(0.0)


def test_zero_weight_rows_do_not_affect_metric():
    target = np.array([1.0, -2.0, 99.0])
    prediction = np.array([0.5, -1.0, -900.0])
    weight = np.array([1.0, 2.0, 0.0])
    expected = weighted_zero_mean_r2_np(target[:2], prediction[:2], weight[:2])
    assert weighted_zero_mean_r2_np(target, prediction, weight) == pytest.approx(expected)


def test_weighted_mse_numpy_and_torch_use_sum_weight_denominator():
    torch = pytest.importorskip("torch")
    target_np = np.array([1.0, 3.0])
    prediction_np = np.array([0.0, 1.0])
    weight_np = np.array([1.0, 3.0])
    expected = 13.0 / 4.0
    assert weighted_mse_np(target_np, prediction_np, weight_np) == pytest.approx(expected)
    result = weighted_mse_torch(
        torch.tensor(target_np, dtype=torch.float64),
        torch.tensor(prediction_np, dtype=torch.float64),
        torch.tensor(weight_np, dtype=torch.float64),
    )
    assert result.item() == pytest.approx(expected)


def test_torch_metric_matches_numpy_when_target_energy_is_positive():
    torch = pytest.importorskip("torch")
    target = np.array([2.0, -1.0, 3.0])
    prediction = np.array([1.0, -0.5, 2.0])
    weight = np.array([1.0, 3.0, 0.5])
    result = weighted_zero_mean_r2_torch(
        torch.tensor(target, dtype=torch.float64),
        torch.tensor(prediction, dtype=torch.float64),
        torch.tensor(weight, dtype=torch.float64),
    )
    assert result.item() == pytest.approx(weighted_zero_mean_r2_np(target, prediction, weight))


def test_torch_zero_energy_boundary_matches_zero_prediction_case():
    torch = pytest.importorskip("torch")
    target = np.zeros(3, dtype=np.float64)
    prediction = np.zeros(3, dtype=np.float64)
    weight = np.ones(3, dtype=np.float64)
    result = weighted_zero_mean_r2_torch(
        torch.tensor(target), torch.tensor(prediction), torch.tensor(weight)
    )
    assert weighted_zero_mean_r2_np(target, prediction, weight) == 0.0
    assert result.item() == 0.0


def test_original_torch_and_numpy_fallbacks_differ_for_zero_target_nonzero_error():
    torch = pytest.importorskip("torch")
    target = np.zeros(2, dtype=np.float64)
    prediction = np.array([1.0, 0.0])
    weight = np.ones(2, dtype=np.float64)
    numpy_result = weighted_zero_mean_r2_np(target, prediction, weight)
    torch_result = weighted_zero_mean_r2_torch(
        torch.tensor(target), torch.tensor(prediction), torch.tensor(weight)
    )
    assert numpy_result == pytest.approx(-1.0 / 1e-12)
    assert torch_result.item() == 0.0


def test_lightgbm_sklearn_eval_metric_callback_on_synthetic_data():
    lightgbm = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(20261130)
    features = rng.normal(size=(32, 4))
    target = features[:, 0] * 0.7 - features[:, 1] * 0.2 + rng.normal(scale=0.1, size=32)
    weight = np.linspace(0.5, 2.0, len(target))
    model = lightgbm.LGBMRegressor(
        n_estimators=3,
        max_depth=2,
        num_leaves=3,
        verbosity=-1,
        random_state=7,
        n_jobs=1,
    )
    model.fit(
        features[:24],
        target[:24],
        sample_weight=weight[:24],
        eval_set=[(features[24:], target[24:])],
        eval_sample_weight=[weight[24:]],
        eval_metric=lightgbm_weighted_zero_mean_r2,
    )
    results = model.evals_result_["valid_0"]["weighted_zero_mean_r2"]
    assert len(results) == 3
    assert np.isfinite(results).all()


def test_wls_recovers_known_coefficients_without_normalizing_them():
    X = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0], [-1.0, 2.0], [3.0, 2.0]],
        dtype=np.float64,
    )
    expected = np.array([0.75, 1.25])
    target = X @ expected
    weight = np.array([1.0, 3.0, 0.5, 2.0, 1.5, 0.75])
    fitted = fit_zero_intercept_wls(X, target, weight)
    np.testing.assert_allclose(fitted, expected, rtol=1e-12, atol=1e-12)
    assert fitted.sum() == pytest.approx(2.0)


def test_wls_satisfies_weighted_normal_equation_for_noisy_target():
    X = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0], [-1.0, 2.0], [3.0, 2.0]],
        dtype=np.float64,
    )
    target = np.array([1.2, -0.3, 1.7, 0.8, 0.6, 3.1])
    weight = np.array([1.0, 3.0, 0.5, 2.0, 1.5, 0.75])
    fitted = fit_zero_intercept_wls(X, target, weight)
    residual = target - X @ fitted
    np.testing.assert_allclose(X.T @ (weight * residual), np.zeros(X.shape[1]), atol=1e-12)


def test_wls_is_invariant_to_common_rescaling_of_sample_weights():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], dtype=np.float64)
    target = np.array([0.3, 1.1, 1.5, 0.2])
    weight = np.array([1.0, 2.0, 0.5, 3.0])
    first = fit_zero_intercept_wls(X, target, weight)
    second = fit_zero_intercept_wls(X, target, weight * 100.0)
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12)


def test_wls_raises_for_singular_prediction_matrix():
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], dtype=np.float64)
    target = np.array([1.0, 2.0, 3.0])
    weight = np.ones(3, dtype=np.float64)
    with pytest.raises(np.linalg.LinAlgError):
        fit_zero_intercept_wls(X, target, weight)