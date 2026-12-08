# Quantitative Trading Research Competition

**USTC × FDU × SJTU · 2026 · Personal research portfolio**

I studied when a model adds value to an existing forecast across 15 anonymous assets, 323 raw features, and 16.4 million labeled rows. On 7.23 million aligned historical predictions, LightGBM and per-asset Ridge scored **0.001423** and **0.001589** in weighted zero-mean R². The blend scored **0.001841** when the fusion coefficients were cross-fitted across five time blocks.

**Competition result.** The frozen three-model submission placed **3rd with a score of 0.00355465** in the recorded October 1 private leaderboard snapshot.

**My role.** I developed the LightGBM and per-asset Ridge research, designed the time-forward comparisons, chose the blend, and integrated and validated the sequential prediction package. The team captain developed TabM.

![LightGBM and Ridge on identical rows, alongside an earlier public submission comparison](assets/fusion_complementarity.png)

## Five-minute read

- **Why blend a tree and a linear model?** Align predictions to identical rows, estimate the blend with weighted least squares, and check performance when the blend weights are re-estimated across time blocks. [LightGBM and Ridge](docs/02_fusion_case.md)
- **Which improvements survived forward validation?** An early residual experiment gained 0.00011213 in R². About 62% came from changing the original weights. A later low-rank candidate improved the blend in one forward window and reversed in the next. [Ablations and rejected candidates](docs/03_increment_tests.md)
- **How did the strategy run in order?** The frozen `Model.predict()` package processed 214,538 calls at 19.90 ms on average. Fifteen calls exceeded the 50 ms limit. [Sequential inference](docs/05_inference_delivery.md)

## Deep dive

| Read | What it covers |
|---|---|
| [Strategy report in Chinese](docs/strategy_report.zh-CN.md) · [English PDF brief](docs/strategy_portfolio_reading.pdf) · [中文 PDF 阅读版](docs/strategy_portfolio_reading.zh-CN.pdf) | Full report adapted from the final package and a short companion for interview review |
| [Research progression](docs/research_progression.md) | Tree and linear baselines, model extensions, selection decisions, and the final freeze |
| [Scoring and validation](docs/01_project_and_method.md) · [Final strategy](docs/04_final_strategy.md) | Weighted zero-mean R², purged time splits, final component configuration, and prediction agreement |
| [Evidence index](docs/06_evidence_and_scope.md) · [Figure data](assets/chart_data.json) | Provenance and comparison scope for reported results |
| [Metric and WLS examples](core_tools/README.md) | Original scoring and blend calculation with tests on synthetic arrays |

The October 1 rank comes from a team-member-supplied cumulative snapshot. The cross-fitted fusion score uses an earlier historical matrix that included a previously examined tail. It measures the blend estimation step for those component identities.

