# Project and method

## Research question

Can several individually weak forecasting models provide complementary information on an anonymous, non-stationary multi-asset time series, and can that complementarity survive time-forward checks and an ordered inference interface?

The competition supplied anonymous features, an evaluation weight, and a future risk-adjusted target. At each `time_id`, the strategy predicted a cross-section of up to 15 assets. The reported training corpus contained 323 raw features and 13.2 million initial rows. A later public label backfill added about 3.2 million rows, bringing the final training range to 16.4 million rows.

## Score

The competition score was Weighted Zero-Mean R²:

$$
R^2_{w,0}=1-\frac{\sum_i w_i(y_i-\hat y_i)^2}{\sum_i w_i y_i^2}.
$$

The reference is the all-zero prediction, so zero predictions score zero. The score is not the conventional centered R². It weights squared errors by the competition-provided `weight` and does not subtract the weighted target mean in the denominator.

## Research sequence

1. Establish a LightGBM baseline and characterize its training-to-future score gap.
2. Test a strongly regularized Ridge model fitted separately by asset.
3. Align out-of-fold predictions by row identity and ask whether Ridge errors differ from LightGBM errors.
4. Treat fusion as a separate estimation layer. Evaluate full-fit weights, time-block cross-fitting, and later deployment observations under their proper scopes.
5. Add candidate models only when they improve a matched ensemble slot on later time periods and preserve operational constraints.
6. Mature the official V00 LightGBM feature contract, select its round count through purged folds, and integrate the final package into the sequential API.

## Validation vocabulary

| Evidence | What it answers | Boundary in this project |
|---|---|---|
| Development OOF | How does a model perform on rows excluded from its fold's fit? | Some feature vocabularies were frozen from an earlier selector and were not re-selected inside every fold |
| Time-forward validation | Does a frozen recipe transfer to a later time interval? | The historical outer interval was revisited and is now post-audit evidence |
| Common-prediction comparison | Do models complement each other on identical rows, labels, and weights? | The row-level matrix is not retained locally for every historical comparison |
| Public-board submission | What score did a complete submitted package receive? | A single aggregate score does not attribute component contributions |
| Private-board snapshot | How did the frozen combined strategy rank at that recorded time? | The 2026-10-01 snapshot was provided by a team member and is not a current official query |
| Refit prediction comparison | Do refit weights reproduce frozen predictions? | It is implementation consistency, not a model-quality or generalization test |

## Reading the visuals

The fusion, residual, and validation charts use separate panels or labels for distinct experiments. No chart treats different model families, validation windows, or frozen strategy identities as one directly comparable leaderboard.
