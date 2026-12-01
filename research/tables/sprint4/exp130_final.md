# EXP-130 final (run 20261201-051041-666509)

Test fraud rate 0.0348 on 92427 rows. Flag thresholds frozen from validation (D252) and re-checked.

| variant | flagged rows | frauds | HR1 lift [95% CI] | p (one-sided) | uid-cluster CI | HR2 diff vs B5 [95% CI] | p |
|---|---|---|---|---|---|---|---|
| primary | 93 | 3 | 0.928 [0.000, 2.212] | 0.5750 | [0.000, 3.181] | +0.0004 [-0.0007, +0.0017] | 0.4600 |
| device | 1136 | 171 | 4.330 [3.737, 4.874] | 0.0000 | [2.977, 5.906] | -0.0006 [-0.0017, +0.0005] | 0.3220 |
| card_device | 93 | 3 | 0.928 [0.000, 2.212] | 0.5750 | [0.000, 3.181] | +0.0010 [-0.0002, +0.0022] | 0.0880 |

Holm F-R (primary variant): HR1 p 0.5750 -> 0.9200; HR2 p 0.4600 -> 0.9200

Lift at L = 0 (descriptive): 5.394 [0.000, 12.299] (no flagged test rows gives nan; 16 flagged)

## D250 (3) labelling-rule count (descriptive)

The data holds email DOMAINS, not addresses, and addresses are billing regions (D251), so common domains and regions link most rows: read the fraud-legit difference, not the level.

| link | share of test frauds | share of test legit |
|---|---|---|
| email_pair | 0.892 | 0.833 |
| address | 0.589 | 0.906 |
| either | 0.995 | 0.997 |
