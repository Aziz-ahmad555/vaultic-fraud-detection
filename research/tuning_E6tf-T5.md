# Tuning E6tf-T5 (xgboost, feature set `t5`)

Generated 2026-12-01 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 5 | 0.8670 | 1125 | 48 |
| scale_pos_weight | 25 | 8 | 0.8642 | 1575 | 102 |

Winner: **none**. Tuned config: `experiments/configs/EXP-106-tf-T5-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 9, 'learning_rate': 0.022506, 'min_child_weight': 1.234647, 'subsample': 0.641132, 'colsample_bytree': 0.601465, 'reg_lambda': 0.002455, 'reg_alpha': 0.05642, 'gamma': 1.037992}`
- scale_pos_weight: `{'max_depth': 6, 'learning_rate': 0.05871, 'min_child_weight': 2.802244, 'subsample': 0.87341, 'colsample_bytree': 0.727006, 'reg_lambda': 0.675136, 'reg_alpha': 1.837621, 'gamma': 1.200146}`
