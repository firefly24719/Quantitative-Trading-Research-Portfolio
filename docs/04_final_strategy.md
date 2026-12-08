# Final strategy and validation

## Submitted model

The frozen package combines three predictions:

$$
\hat y=0.4596861098L+0.6592199648R+0.2T.
$$

where (L) is the mean prediction from three V00-468 LightGBM models, (R) is a per-asset Ridge prediction on 323 raw features, and (T) is the mean of four TabM seed predictions. The weights are fixed, non-normalized output weights.

The LightGBM and Ridge coefficients were carried forward from the historical LGBM/Ridge WLS calibration. The TabM coefficient 0.2 came from earlier public-board comparisons against an older base. Those choices were not jointly refitted on the final three components. The final combined package did not have a same-private-window component ablation.

## Final component contracts

| Component | Final identity | Selection or fit information |
|---|---|---|
| V00-468 LightGBM | 468 columns: raw323, asset ID, and 144 history columns; seeds 2026, 2027, 2028; 363 rounds each | Purged five-fold best rounds 401, 242, 269, 622, 283; mean 363.4, frozen at 363. Top48 history sources were selected earlier and then frozen, so the five folds were not a fold-local nested feature-selection pipeline |
| Ridge | raw323, fit separately for 15 assets, alpha (10^7) | Early 700k alpha scan favored strong shrinkage. Final refit used all available public labels |
| TabM | 250 raw + 75 historical numeric features and a 4-dimensional asset embedding; four seeds averaged | 90/10 training contract; 0..999899 train, 999900..999999 purge, 1000000..1105919 validation; per-seed best checkpoint |

TabM model development was led by the team captain. I led the cross-model comparisons, the fusion decisions, inference integration, and the refit consistency audit.

## Time-forward structure

The project used several different validation contracts. The early common OOF origins, the later outer interval, and the final V00 five-fold round-selection split answer different questions. The outer interval was examined repeatedly and is now post-audit evidence. The final five-fold split selected V00 rounds; it did not generate the final LGBM/Ridge fusion weights.

![Validation contracts](../assets/validation_contracts.png)

The early forward fits used 100-time-ID gaps. The V00 example shows fold 2 of symmetric development cross-validation, with a 30-observation purge at both edges omitted at this scale. The TabM train/validation split used a separate 100-time-ID gap. [Strategy report §2](strategy_report.zh-CN.md#section-2)

## Private-board result

The submitted strategy report records a 2026-10-01 private-board snapshot at rank 3 and score 0.00355465. It also records twelve cumulative snapshots from September 16 through October 1, with ranks 2–3. The October 1 value was supplied by a team member. These are cumulative package observations, not independent daily test sets.

![Recorded private-board snapshots](../assets/private_board_snapshots.png)

## Component reproduction checks

The reported final-window comparison spans `time_id=1000000..1105919`, 1,544,961 rows. The LGBM three-refit mean and Ridge refit predictions were reported nearly identical to their frozen counterparts. The four-seed TabM mean had correlation 0.9952173 with a visibly larger amplitude difference. The TabM training launcher was an equivalent reimplementation because the original 90/10 launcher was not retained.

The report also gives a full-combination cached-prediction correlation of 0.9998056 and a scan across 5,008 sliding windows with a minimum correlation of 0.9986962. These are cached-prediction diagnostics. Separate local `Model.predict()` replay windows also exceeded 0.99, but the organizers choose the official continuous interval. None of these local checks is presented as an organizer pass.
