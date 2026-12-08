# Source provenance and dependency record

Prepared 2026-11-30 in a new workspace outside the original `market_forecasting` repository and the independent research archive.

| Recovered item | Original source | Original SHA-256 | Recovery method |
|---|---|---|---|
| NumPy/PyTorch/LightGBM metric module | `src/market_forecasting/metrics.py` | `702995b50fdf19910e0ce85669d2003b448ab3dae88bed9a96b825ad22b5ce02` | Byte-for-byte copy |
| Original metric tests | `tests/test_metrics.py` | `c692fdf68556fa96d71915c624d81210de4fe4fdd96d2a5408a718f7c6c5ba81` | Byte-for-byte copy |
| Zero-intercept WLS solver | `scripts/lgbm_ridge_blend_40w_to_888w.py`, `fit_zero_intercept_wls` | `0ad0b401d4b2c43ebfe98f0d9e779f850c4f2fd2f7467f98502be7888106765a` | Function body copied verbatim into `src/market_forecasting/fusion.py`; data-loading and submission code were not copied |

## Dependencies used by these tools

- NumPy is required for the metric and WLS functions.
- PyTorch is imported only by the optional Torch metric functions.
- LightGBM is not imported by the callback itself. The optional integration test uses LightGBM to exercise the callback through `LGBMRegressor.fit()`.
- PyTest runs the recovery tests.

The verification runtime was Python 3.11.9, NumPy 2.4.6, PyTorch 2.13.0+cu130, LightGBM 4.6.0, and PyTest 9.1.1. The source project does not declare a license in its root. No license was added here. No official LightGBM competition addendum code or TabM source was copied into this workspace.

## Public-release status

This is a local verification workspace. It is not licensed for redistribution. The original metric module contains a PyTorch zero-denominator fallback mismatch with its NumPy implementation. This workspace keeps the source unchanged and tests that behavior explicitly. Decide whether to align the backend fallback in a later reviewed patch.