# E7 final (EXP-107-final, run 20261201-022513-465109)

GraphSAGE reads no label; the comparator's setting-C graph features include delayed-label columns (review S2). xgb_no_label drops those columns with the same hyperparameters (descriptive, no tuning).

| model | rows | test PR-AUC [95% CI] |
|---|---|---|
| gnn | all | 0.4230 [0.4064, 0.4408] |
| xgb | all | 0.5510 [0.5343, 0.5686] |
| xgb_no_label | all | 0.5386 [0.5209, 0.5550] |
| gnn_available | available | 0.5154 [0.4912, 0.5389] |
| xgb_available | available | 0.6244 [0.6009, 0.6473] |

## Holm family F-E7 (GraphSAGE - XGBoost; primary all test rows, two-sided)

| rows | diff [95% CI] | relative | p | p Holm |
|---|---|---|---|---|
| all_test_rows | -0.1280 [-0.1411, -0.1152] | -23.2% | 0.0000 | 0.0000 |
| graph_available_rows | -0.1090 [-0.1260, -0.0915] | -17.5% | 0.0000 | 0.0000 |

## Descriptive

- gnn_minus_xgb_no_label: -0.1156 [-0.1277, -0.1030]
- xgb_minus_xgb_no_label: +0.0124 [+0.0088, +0.0165]

Limitations: best GNN epoch at the fixed 6-epoch cap in tuning (D255); hop 2 takes up to 5 entities in type order, so uid is often not reached (D253, review N3).
