# Tuning E6tf-B (xgboost, feature set `t5+graph-B`)

Generated 2026-12-01 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 9 | 0.8694 | 600 | 44 |
| scale_pos_weight | 25 | 4 | 0.8774 | 1550 | 107 |

Winner: **scale_pos_weight**. Tuned config: `experiments/configs/EXP-106-tf-B-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 8, 'learning_rate': 0.032953, 'min_child_weight': 4.443084, 'subsample': 0.863871, 'colsample_bytree': 0.892632, 'reg_lambda': 0.007144, 'reg_alpha': 1.059281, 'gamma': 0.484359}`
- scale_pos_weight: `{'max_depth': 8, 'learning_rate': 0.039712, 'min_child_weight': 6.197949, 'subsample': 0.622213, 'colsample_bytree': 0.411279, 'reg_lambda': 0.002764, 'reg_alpha': 0.422006, 'gamma': 0.690915}`
