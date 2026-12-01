# Tuning E7-xgb (xgboost, feature set `tabular_graph`)

Generated 2026-11-29 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 10 | 0 | 0.5608 | 1225 | 22 |
| scale_pos_weight | 10 | 0 | 0.5754 | 1675 | 21 |

Winner: **scale_pos_weight**. Tuned config: `experiments/configs/EXP-107-xgb-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 8, 'learning_rate': 0.039712, 'min_child_weight': 6.197949, 'subsample': 0.622213, 'colsample_bytree': 0.411279, 'reg_lambda': 0.002764, 'reg_alpha': 0.422006, 'gamma': 0.690915}`
- scale_pos_weight: `{'max_depth': 10, 'learning_rate': 0.056493, 'min_child_weight': 22.136915, 'subsample': 0.764447, 'colsample_bytree': 0.697631, 'reg_lambda': 5.03949, 'reg_alpha': 0.001924, 'gamma': 0.435646}`

## Warnings during tuning

None (apart from 0 deprecation/future warnings).
