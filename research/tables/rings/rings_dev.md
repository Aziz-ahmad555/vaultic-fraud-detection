# Ring development run (validation only, D249 / D250 / D251)

Development numbers on validation days 128-150; the test period was not loaded. No hypothesis is tested here.

| variant | in a ring | lift (any ring) | threshold | flagged | lift (flagged) | fraud recall | median ring uids | largest ring |
|---|---|---|---|---|---|---|---|---|
| primary | 0.187 | 1.15 | 0.9736 | 50 | 3.44 | 0.003 | 5 | 4833 |
| device | 0.013 | 4.31 | 0.4866 | 444 | 5.55 | 0.041 | 4 | 1568 |
| card_device | 0.187 | 1.15 | 0.9691 | 50 | 3.44 | 0.003 | 5 | 4438 |

Lift by ring size (validation rows in a ring of that size):

| variant | 3-9 | 10-99 | 100-999 | 1000+ |
|---|---|---|---|---|
| primary | 0.41 (3245 rows) | 0.92 (5957 rows) | 0.00 (208 rows) | 3.24 (1926 rows) |
| device | 0.56 (51 rows) | 0.00 (5 rows) | - | 4.59 (743 rows) |
| card_device | 0.41 (3298 rows) | 0.94 (6009 rows) | 0.00 (208 rows) | 3.35 (1814 rows) |
