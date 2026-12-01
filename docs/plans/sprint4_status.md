# Sprint 4 (fraud rings and a GraphSAGE view): status and handoff

Updated 2026-12-01, after all three final runs and the dashboard step (lean workflow, D243). The plan
is in `docs/plans/sprint4_plan.md`; the pre-registration is `research/preregistration_sprint4.md`
(D249, D250), frozen in `research/frozen_sprint4.md` (commit `011c83d`).

The work is on branch `sprint4-graph`, in the worktree `.worktrees/sprint4-graph`, based on
`phase0-1` (nothing on `phase0-1` is missing from the branch). Not merged; Aziz merges when CI is green.

## Steps

| # | Step | Commit(s) | Decision |
|---|---|---|---|
| — | Pre-registration and plan | `e6b641d`, `24eaf92` | D249, D250 |
| 0 | Novelty check (`research/literature/sprint4_novelty_check.md`) | `c1b416b` | — |
| 1 | Ring module (`src/vaultic/features/rings.py`) | `959d49e` | D251 |
| 2 | Ring development run, validation only (EXP-130-dev) | `0f67d16` | D252 |
| 3 | Strictly temporal sampler; `torch_geometric` in `.venv-torch` | `5d9f5f9` | D253 |
| 4 | GraphSAGE view and E7 tuning on validation | `eedf7e3`, `faefc2d` | D254, D255 |
| 5 | E6 feature files (A/B, D250 entity sets, delay sweep) and tuning | `60cb32f`, `818caf0` | D256, D257 |
| 6 | Review fixes, final-run guards, dry runs, freeze | `ac0a835`, `011c83d`, `c64a80a` | D258, FREEZE |
| 6 | Final runs E6 → E7 → EXP-130 (one each, FINAL-STARTED pushed first) | `b8ffd44`…`0595ace` | — |
| 7 | Dashboard: rings, Sprint 4 tables, challenger score | `ae1840a` | D259 |

## Results (test days 151-182, 92,427 rows, 5 seeds, 1,000 paired bootstrap resamples)

**E6, graph leakage (EXP-106-final; `research/tables/sprint4/e6_final.md`).** PR-AUC A 1.0000,
B 0.6515 [0.6355, 0.6682], C 0.6459 [0.6296, 0.6626]; B5 0.6494.
- H3a A > C: +0.3541, Holm p < 0.001, **supported**.
- H3b A > B (label leakage): +0.3485, p < 0.001, **supported**.
- H3c B > C (edge leakage): +0.0057 [+0.0029, +0.0084], p < 0.001, **supported but small** (+0.9%);
  it vanishes with device-only (-0.0003) and card + device (+0.0020, CI spans 0) entities (D250).
- Delay sweep (descriptive), setting C: L 0 0.6808, 7 0.6507, 30 0.6459, 60 0.6416.
- Setting C adds nothing over B5: -0.0035 [-0.0072, +0.0003].

**E7, GraphSAGE vs graph features + XGBoost (EXP-107-final; `e7_final.md`).** GraphSAGE 0.4230
[0.4064, 0.4408] vs XGBoost 0.5510 [0.5343, 0.5686].
- H7a (two-sided, all rows): -0.1280 [-0.1411, -0.1152], p < 0.001: they differ, **GraphSAGE lower**.
- H7b (rows with graph evidence): 0.5154 vs 0.6244, -0.1090, p < 0.001, GraphSAGE lower.
- Not only labels: XGBoost without its graph label columns is 0.5386, still 0.116 above GraphSAGE.
- Limitations: best tuning epoch at the 6-epoch cap; hop 2 often does not reach the uid node.

**Rings (EXP-130-final; `exp130_final.md`).** The frozen flag threshold flags 93 test rows (3 frauds).
- HR1 (more fraud among flagged rows): lift 0.93 [0.00, 2.21], Holm p 0.92, **not supported**.
- HR2 (ring features add to B5): +0.0004 [-0.0007, +0.0017], Holm p 0.92, **not supported**.
- Descriptive: device-only rings flag 1,136 rows with lift 4.33 [3.74, 4.87] (uid-cluster CI
  [2.98, 5.91]), but do not improve B5 (-0.0006).
- D250 (3): almost every test transaction, fraud or not, shares an email domain or billing region with
  an earlier known fraud (domains and regions are hubs), so the count does not separate the classes.

## Dashboard (step 7, D259)

Real-data mode only (`VITE_DATA_SOURCE=http` with `platform_server`); the mock keeps its synthetic rings.
- Build the served files once per machine: `python -m vaultic.sprint4.dashboard_data` (writes
  `data/interim/sprint4_dashboard/`, not committed; refuses unless the recomputed ring features equal
  EXP-130-final's for every test row).
- Network: rings of the as-of day (registered L = 30 only; another L is reported, not applied), score
  parts, members outlined on the graph. Early test days: a ring's links lie before day 151 and the
  page says so.
- Model lab: E6, delay sweep, E7 and ring tables with the registered verdicts.
- Case: "Ring member" badge and the GraphSAGE score labelled "Challenger, not part of the evaluated MVAF".
- Not changed: the copilot still says ring detection is not yet built (E20-frozen copilot code).

## Checks before the PR

- Related Python tests (sprint4 API, auth, sprint4 final, demo server): 89 passed, 2 skipped; ruff and
  black clean. Leakage tests ran at steps 1-6 (ring and graph-setting cases in `tests/test_leakage.py`).
- Dashboard: type check clean, 132 / 132 vitest, production build passes; the three pages checked in
  the browser against the real backend.
- Freeze check: every code row of the five freeze records matches (CRLF normalised); data rows match by
  size + sha256, except two rows of `frozen_final.md` that point into the deleted `phase7-prep`
  worktree (gap that predates this work).
- Full suite: left to CI (D243).

## Open points for Aziz

- Paper 1 wording: H3c is statistically supported but tiny and not robust to the entity set; the
  label-leakage result (H3b) is the main finding.
- Rings: as registered, a negative result; device-only rings are a descriptive lead, not a claim.
- Merge `sprint4-graph` into `phase0-1` when CI is green.
- Next free decision number: D260.
