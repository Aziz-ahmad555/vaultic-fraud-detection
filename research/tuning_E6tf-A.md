# Tuning E6tf-A (xgboost, feature set `t5+graph-A`)

Generated 2026-12-01 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 9 | 0.9611 | 525 | 34 |
| scale_pos_weight | 25 | 4 | 0.9624 | 375 | 49 |

Winner: **scale_pos_weight**. Tuned config: `experiments/configs/EXP-106-tf-A-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 6, 'learning_rate': 0.056968, 'min_child_weight': 1.952888, 'subsample': 0.642772, 'colsample_bytree': 0.840506, 'reg_lambda': 0.010873, 'reg_alpha': 0.017173, 'gamma': 0.724787}`
- scale_pos_weight: `{'max_depth': 9, 'learning_rate': 0.08743, 'min_child_weight': 27.351435, 'subsample': 0.862885, 'colsample_bytree': 0.319343, 'reg_lambda': 0.251769, 'reg_alpha': 0.36583, 'gamma': 0.539513}`
