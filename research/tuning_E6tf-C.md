# Tuning E6tf-C (xgboost, feature set `t5+graph-C`)

Generated 2026-12-01 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 13 | 0.8281 | 275 | 33 |
| scale_pos_weight | 25 | 7 | 0.8614 | 675 | 98 |

Winner: **scale_pos_weight**. Tuned config: `experiments/configs/EXP-106-tf-C-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 3, 'learning_rate': 0.28934, 'min_child_weight': 31.005126, 'subsample': 0.99275, 'colsample_bytree': 0.833425, 'reg_lambda': 9.182374, 'reg_alpha': 0.094681, 'gamma': 1.207078}`
- scale_pos_weight: `{'max_depth': 8, 'learning_rate': 0.071736, 'min_child_weight': 9.900791, 'subsample': 0.692552, 'colsample_bytree': 0.491374, 'reg_lambda': 0.002207, 'reg_alpha': 1.000165, 'gamma': 0.865752}`
