# How per-asset Ridge improved the LightGBM blend

## Question

Could a strongly regularized linear model improve the tree forecast on the same observations?

## Design

The team built a shared prediction matrix with the same `row_id`, `time_id`, `asset_id`, target, and competition weight for both models. The development portion contained three time-forward OOF origins:

| Origin | Fit interval | Purge | OOF interval |
|---|---|---|---|
| 400k | 0..399899 | 399900..399999 | 400000..499999 |
| 500k | 0..499899 | 499900..499999 | 500000..599999 |
| 600k | 0..599899 | 599900..599999 | 600000..699999 |

The later pooled calibration matrix also included `700100..888479`. That tail had been examined during the research process, so the pooled coefficient fit is a deployment calibration rather than an untouched outer estimate.

The reported fusion fit used the original, non-normalized model predictions and solved a zero-intercept weighted least-squares problem:

$$
\min_{a,b}\sum_i w_i(y_i-aL_i-bR_i)^2.
$$

## Result on the recorded common matrix

| Model or fit | Weighted Zero-Mean R² |
|---|---:|
| Older LightGBM | 0.00142253 |
| Per-asset Ridge | 0.00158887 |
| Pooled WLS fit | 0.00187248 |
| Five-block fusion-layer cross-fit | 0.00184084 |

The July 18 deployment record showed a prediction correlation of 0.61160 and sign agreement of 66.26% between the older tree and full-data Ridge. On the July 25 common matrix, Ridge also outscored the older tree. The pooled WLS coefficients were 0.4596861 for LightGBM and 0.6592200 for Ridge. Their relative size and total scale both affect the prediction.

Separately, the recorded public submission comparison moved from 0.00266104 for the earlier LightGBM submission to 0.00332969 for the LGBM/Ridge submission. This board observation concerns complete submitted packages and is not the same statistic as the common-matrix scores above.

## Decision and limit

I retained per-asset Ridge after the matched historical blend outscored both components. The final submission carried those two coefficients forward after the LightGBM model was updated and TabM was added. That migration used earlier deployment observations. The final private-board score measures the combined submission.

![Shared-row component and fusion scores](../assets/fusion_complementarity.png)

**Source scope:** values retained in the submitted strategy report, the private research ledger, and the preserved fusion receipt. The row-level matrix is absent from the public candidate, so these values are not recomputed here.
