# Engineering delivery

## Ordered inference

The final entry point accepts one `time_id` cross-section per call and requires strictly increasing time. It validates the asset IDs, creates the component-specific inputs from the same visible rows and persistent per-asset history, obtains the three component predictions, and applies the frozen formula.

| Step | Implementation responsibility |
|---|---|
| Input checks | One time ID per call, strictly increasing time, valid assets, expected feature columns |
| LightGBM features | Build 144 history columns from 48 fixed source features using lag1, diff1, and five-observation mean |
| Ridge input | Apply stored per-asset centers and scales to raw323, then per-asset linear prediction |
| TabM input | Build the separately frozen 325 numeric features and asset embedding, normalize and average four seeds |
| Ensemble | Apply fixed non-normalized weights from `strategy_config.json` |
| Output checks | Require one finite prediction per input row and preserve row order |

![Final ordered prediction architecture](../assets/final_inference_architecture.png)

## Runtime record

The full public-window replay covered 3,217,458 rows and 214,538 calls. It averaged 19.90 ms per call. Fifteen calls exceeded 50 ms, affecting 225 rows. A separate 100,000-call run recorded 21.57 ms mean, 23.95 ms at P95, and 25.38 ms at P99. The full replay exited successfully and produced finite outputs.

These are recorded historical runtime receipts, not a fresh benchmark of this portfolio candidate. The three local sequential replay windows exceeded 0.99 prediction correlation against the frozen package. They are local entry-level checks, not the organizers' selected-window result.

## Package identity and release boundary

The frozen inference package manifest records all three final components and their checksums. This public portfolio candidate intentionally does not copy the package's model weights or reproduce the full submitted inference tree. It also omits competition data, private prediction arrays, credentials, machine-specific paths, and teammate TabM training source.

The recovery workspace's small metric and WLS utilities can be run independently on synthetic values. Full LightGBM and Ridge training requires the competition datasets and cache construction. Historical OOF and fusion results cannot all be recalculated because the shared row-level prediction matrix is no longer present locally.
