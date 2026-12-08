# Case study: separating reweighting from a new residual signal

## The question

When a residual-adjusted ensemble improves, did a new model direction help, or did the existing LightGBM/Ridge weights simply change?

## Early P2 decomposition

On the reported older-model outer comparison, the base ensemble scored 0.00174768. The revised LGBM/Ridge weighting accounted for about +0.00006942. Adding the residual component contributed about +0.00004271, for a total revised score of 0.00185981 and a total difference of +0.00011213.

This decomposition changed the interpretation. The combined increase was not wholly new residual information. Most of it came from reweighting the existing components.

## A later frozen P2 recipe

A later, separately frozen recent zero-intercept Ridge correction used a different training cutoff and evaluation contract. It moved the reported outer score from 0.0019094600 to 0.0019414362, a difference of +0.0000319762. Fourteen of nineteen 10k time blocks were positive, with a worst block of -0.00004912. Its public-board submission was recorded around 0.003433 before and 0.0034629984 after.

These two P2 results refer to different experiments and baselines. They are shown separately and must not be added together.

## A residual model that failed on the next window

Cycle 5 cross-fitted an all-feature Ridge on base-model residuals. It passed an inner diagnostic, then scored -0.0905731125 relative to its control on the frozen origin600 evaluation. Only 3 of 10 time blocks and 1 of 15 assets were positive, with the result concentrated in one asset. The fixed recipe was rejected.

The result does not disprove every residual model. It shows that this residual definition and training recipe failed to transfer, even after inner selection. This failure helped make “candidate standalone score” insufficient for promotion. Candidates needed an aligned comparison against the stronger strategy in the same output slot.

![Residual and reweighting decomposition](../assets/p2_decomposition.png)

![Examples of candidate decisions](../assets/candidate_decisions.png)

## A second example: cross-sectional target decomposition

I kept the tree model’s cross-asset mean prediction and replaced its asset-specific deviations. Development out-of-fold R² rose from 0.00208157 to 0.00227136. After refitting the release recipe with stronger regularization, the submission scored 0.00300794 on the public leaderboard against 0.00311565 for the V00-468 control. I dropped the release recipe. The comparison reflects both the target decomposition and the changes made for release. [Strategy report §4](strategy_report.zh-CN.md#section-4)

**Source scope:** values retained in the submitted strategy report, the private research ledger, and the preserved P2 and residual receipts. The early P2 decomposition and later frozen P2 result have distinct model identities and intervals.
