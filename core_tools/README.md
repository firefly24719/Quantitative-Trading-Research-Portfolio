# P0 Core Research Tools Recovery

This isolated workspace contains two small, data-free research utilities recovered from the original project: the Weighted Zero-Mean R² metric and the zero-intercept WLS coefficient solver used for LGBM/Ridge fusion.

The original `metrics.py` and `test_metrics.py` were copied byte-for-byte. The WLS function body was copied from the original fusion script without changing its calculation. This workspace contains no competition data, predictions, model weights, API credentials, or teammate TabM training source.

## Run

Use Python 3.11 or later with NumPy. PyTest, LightGBM, and PyTorch are needed for the optional integration checks.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path "src")
python -m pytest -q
```

The tests use small deterministic synthetic arrays. The LightGBM test trains a three-round estimator only to verify the custom evaluation callback signature. It is not a competition experiment and does not reproduce historical scores or fusion coefficients.

## Metric contract

For valid nonnegative sample weights, the score is `1 - sum(w * (y - prediction)^2) / sum(w * y^2)`. The reference prediction is zero, so an all-zero prediction scores zero. NumPy and LightGBM use the NumPy implementation. PyTorch agrees when target energy is above `eps`. The original PyTorch fallback returns zero whenever target energy is at or below `eps`, while NumPy returns a large negative sentinel if prediction error remains. A test records this original edge-case mismatch. Competition targets have positive aggregate weighted energy, so this branch is a defensive boundary rather than a normal scoring case.

The original functions do not validate shapes, non-finite values, or negative weights. Callers must provide aligned finite arrays with nonnegative weights. The recovery preserves the source calculation and reports this limitation instead of silently changing it.

## Fusion contract

`fit_zero_intercept_wls(X, y, w)` solves `(X.T @ W @ X) beta = X.T @ W @ y`. There is no intercept, nonnegative constraint, or normalization. `w` is the per-row sample weight used by the competition score. The returned coefficients are raw WLS coefficients. Dividing them by their sum for presentation is a separate display operation and is not done by this function.

No open-source license is declared in this temporary recovery workspace. Public redistribution requires a separate license and provenance review.