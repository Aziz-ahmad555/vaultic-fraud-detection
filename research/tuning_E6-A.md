# Tuning E6-A (xgboost, feature set `b5_graph_A`)

Generated 2026-11-30 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 3 | 0.9999 | 250 | 11 |
| scale_pos_weight | 25 | 4 | 0.9999 | 125 | 12 |

Winner: **scale_pos_weight**. Tuned config: `experiments/configs/EXP-106-A-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 9, 'learning_rate': 0.036221, 'min_child_weight': 1.314121, 'subsample': 0.596175, 'colsample_bytree': 0.457185, 'reg_lambda': 0.014928, 'reg_alpha': 0.018107, 'gamma': 3.23336}`
- scale_pos_weight: `{'max_depth': 9, 'learning_rate': 0.088265, 'min_child_weight': 5.302466, 'subsample': 0.662238, 'colsample_bytree': 0.469346, 'reg_lambda': 0.012637, 'reg_alpha': 0.026419, 'gamma': 4.602213}`

## Warnings during tuning

None (apart from 0 deprecation/future warnings).
