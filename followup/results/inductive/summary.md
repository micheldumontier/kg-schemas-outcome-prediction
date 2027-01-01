# Inductive 24-hour evaluation (seed 0, ten folds, 2,000 epochs)

Weighted one-vs-rest AUC. Differences use the corrected resampled t-test (95% CI), without adjustment for multiple comparisons.
Gradient boosting has mean AUC 0.813 on the same folds. See `followup/kg/INDUCTIVE.md` for scope and limits.

| Graph | Inductive AUC (SD) | Original AUC | Inductive - original | Inductive - original graph, train-only standardisation | Inductive - gradient boosting |
|---|---|---|---|---|---|
| sphn_ts | 0.796 (0.027) | 0.791 | +0.005 (-0.015 to +0.025), p = 0.574 | -0.001 (-0.019 to +0.016), p = 0.875 | -0.017 (-0.031 to -0.002), p = 0.028 |
| caresm_ts | 0.808 (0.033) | 0.808 | +0.000 (-0.019 to +0.020), p = 0.981 | +0.000 (-0.017 to +0.017), p = 0.977 | -0.005 (-0.026 to +0.016), p = 0.637 |
| caresm_comp | 0.805 (0.026) | 0.805 | -0.000 (-0.018 to +0.018), p = 0.999 | not run | -0.008 (-0.026 to +0.009), p = 0.325 |

| Schema contrast | Inductive | Original |
|---|---|---|
| caresm_ts - sphn_ts | +0.012 (-0.013 to +0.037), p = 0.302 | +0.017 (-0.023 to +0.057), p = 0.368 |
| caresm_comp - caresm_ts | -0.004 (-0.025 to +0.018), p = 0.723 | -0.003 (-0.041 to +0.034), p = 0.846 |
| caresm_comp - sphn_ts | +0.008 (-0.009 to +0.026), p = 0.311 | +0.014 (-0.014 to +0.041), p = 0.299 |
