# E6 final (EXP-106-final, run 20261130-224149-376629)

L varies for the graph features only; B5's label-derived base features keep L = 30 (review S3, D258). A and B features are computed from all rows, test period included, by their definition (review S4).

| arm | features | test PR-AUC [95% CI] | ROC-AUC | recall at 1% FPR |
|---|---|---|---|---|
| A | b5_graph_A | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 |
| B | b5_graph_B | 0.6515 [0.6355, 0.6682] | 0.9392 | 0.5674 |
| C | b5_graph_C | 0.6459 [0.6296, 0.6626] | 0.9366 | 0.5608 |
| C_nohub | b5_graph_C | 0.6483 [0.6320, 0.6648] | 0.9378 | 0.5600 |
| B_L0 | b5_graph_B_L0 | 0.6785 [0.6625, 0.6944] | 0.9467 | 0.5938 |
| B_L7 | b5_graph_B_L7 | 0.6562 [0.6397, 0.6722] | 0.9399 | 0.5737 |
| B_L60 | b5_graph_B_L60 | 0.6491 [0.6328, 0.6657] | 0.9383 | 0.5670 |
| C_L0 | b5_graph_C_L0 | 0.6808 [0.6649, 0.6969] | 0.9463 | 0.5938 |
| C_L7 | b5_graph_C_L7 | 0.6507 [0.6345, 0.6669] | 0.9386 | 0.5627 |
| C_L60 | b5_graph_C_L60 | 0.6416 [0.6255, 0.6580] | 0.9366 | 0.5567 |
| A_device | b5_graph_A_device | 0.9713 [0.9668, 0.9758] | 0.9961 | 0.9600 |
| B_device | b5_graph_B_device | 0.6512 [0.6346, 0.6673] | 0.9397 | 0.5634 |
| C_device | b5_graph_C_device | 0.6515 [0.6346, 0.6680] | 0.9392 | 0.5650 |
| A_card_device | b5_graph_A_card_device | 0.9998 [0.9993, 1.0000] | 1.0000 | 0.9997 |
| B_card_device | b5_graph_B_card_device | 0.6510 [0.6350, 0.6677] | 0.9390 | 0.5644 |
| C_card_device | b5_graph_C_card_device | 0.6489 [0.6324, 0.6653] | 0.9383 | 0.5612 |

B5 (stored, same rows and resamples): 0.6494 [0.6331, 0.6659]

## Holm family F-E6 (primary A - C)

| gap | diff [95% CI] | relative | p | p Holm |
|---|---|---|---|---|
| A-C | +0.3541 [+0.3374, +0.3704] | +54.8% | 0.0000 | 0.0000 |
| A-B | +0.3485 [+0.3318, +0.3645] | +53.5% | 0.0000 | 0.0000 |
| B-C | +0.0057 [+0.0029, +0.0084] | +0.9% | 0.0000 | 0.0000 |

## D250 entity sets (descriptive)

| entity set | gap | diff [95% CI] |
|---|---|---|
| device | A-C | +0.3198 [+0.3039, +0.3360] |
| device | A-B | +0.3201 [+0.3049, +0.3362] |
| device | B-C | -0.0003 [-0.0026, +0.0019] |
| card_device | A-C | +0.3508 [+0.3344, +0.3673] |
| card_device | A-B | +0.3488 [+0.3321, +0.3648] |
| card_device | B-C | +0.0020 [-0.0006, +0.0047] |

C - C without g_shared_nonhub (descriptive): -0.0025 [-0.0038, -0.0012]

## Minus B5 (descriptive)

- A - B5: +0.3506 [+0.3341, +0.3669]
- B - B5: +0.0022 [-0.0009, +0.0054]
- C - B5: -0.0035 [-0.0072, +0.0003]
