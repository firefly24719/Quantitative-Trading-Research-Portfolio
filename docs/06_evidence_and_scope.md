# Evidence index

The published-facing figures use historical aggregate results. This index gives the evaluation object, provenance and limits of each comparison.

| Result | Comparison and scope | Source record |
|---|---|---|
| LightGBM and Ridge complementarity | July 25, 7,231,189 common rows across three time-forward OOF origins and a previously examined tail. The five-block cross-fit re-estimated the fusion layer. The July 18 submission comparison used complete packages. | [Strategy report §3](strategy_report.zh-CN.md#section-3). Archive records `LGBM_RIDGE_COMMON_OOF_BLEND`, `submission_history_20260718.md` and `fusion_recipe.json`. |
| Residual and reweighting ablation | Early outer-window increment decomposed by changing the weights first, then adding the residual. The separately frozen July 27 model has different coefficients and a separate recipe. | [Ablation case](03_increment_tests.md). Archive records `P2_OLD_RESIDUAL_ABLATIONS`, `P2_FIXED_ZERO_INTERCEPT_FREEZE` and `p2_protocol_correction_20260731.md`. |
| Candidate screening | Two forward windows compare changes to the then-current 258-round V00-468, Ridge and early TabM blend. The cross-fitted residual’s first reported result comes from an internal three-fold comparison. | [Strategy report §4](strategy_report.zh-CN.md#section-4). Archive `cycle1_to_cycle7_closeout_index_20260902.md`. |
| Round selection and model identity | Five purged folds for LightGBM round selection, a later development check and full-label refit. The TabM 90/10 checkpoint split applies to TabM alone. | [Strategy report §2](strategy_report.zh-CN.md#section-2). Package `strategy_config.json`, `v00_round_selection.json`, `ridge_training.json` and `tabm_training_summary.json`. |
| Private leaderboard | September 14 after data repair and 12 cumulative snapshots through October 1. The final October 1 score was supplied by a team member. Each snapshot measures the frozen package. | [Strategy report §5](strategy_report.zh-CN.md#section-5). |
| Runtime and prediction agreement | Full-window timing, component prediction comparisons, cached sliding windows and three local sequence replays. The latter checks measure refit agreement through the inference entry point. | [Strategy report §6](strategy_report.zh-CN.md#section-6) · [§7](strategy_report.zh-CN.md#section-7). Package `lgbm_three_refit_mean_comparison_20261007.json`, `full_axis_mape_diagnostics_20261007.json` and `entry_replay_20261010.json`. |
| Metric and WLS software tests | Synthetic numerical checks and callback integration. Competition outcomes come from the historical records above. | [Core tool provenance](../core_tools/SOURCE_PROVENANCE.md). |

The [source version record](source_version.md) identifies the submitted report by hash. [Figure data](../assets/chart_data.json) contains the plotted values. Original package members, row-level predictions, and research receipts are held separately.
