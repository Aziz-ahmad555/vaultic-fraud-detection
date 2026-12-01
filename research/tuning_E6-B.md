# Tuning E6-B (xgboost, feature set `b5_graph_B`)

Generated 2026-11-30 by `python -m vaultic.eval.tune`. Validation period only; validation PR-AUC is checked every 25 rounds for median pruning (after 10 complete trials, never before 200 rounds) and early stopping (max 2000 trees, stop after 100 rounds without improvement; learning rate 0.02–0.3). Same sampler seed and budget per arm. Device: cpu (GPU and CPU results can differ slightly).

| weighting | trials | pruned | best val PR-AUC | trees | total minutes |
|---|---|---|---|---|---|
| none | 25 | 8 | 0.6833 | 700 | 46 |
| scale_pos_weight | 25 | 8 | 0.6757 | 1100 | 54 |

Winner: **none**. Tuned config: `experiments/configs/EXP-106-B-tuned.yaml`.
These validation scores are optimistic (the same period chose the hyperparameters and the stopping point); the harness run of the tuned config gives the comparable numbers.

Best parameters per arm:

- none: `{'max_depth': 10, 'learning_rate': 0.039166, 'min_child_weight': 1.757212, 'subsample': 0.698677, 'colsample_bytree': 0.839574, 'reg_lambda': 0.012012, 'reg_alpha': 1.447301, 'gamma': 1.69192}`
- scale_pos_weight: `{'max_depth': 9, 'learning_rate': 0.047739, 'min_child_weight': 17.033833, 'subsample': 0.767149, 'colsample_bytree': 0.604277, 'reg_lambda': 5.859129, 'reg_alpha': 0.01134, 'gamma': 0.206738}`

## Warnings during tuning

None (apart from 0 deprecation/future warnings).
