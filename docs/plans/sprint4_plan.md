# Sprint 4: fraud rings and a GraphSAGE view (plan)

Branch `sprint4-graph` (worktree `.worktrees/sprint4-graph`, from `origin/phase0-1`). Protocol and
hypotheses: `research/preregistration_sprint4.md` (D249). Lean workflow (D243): related tests and
the freeze check locally, the full suite in CI, one review session in a new session before the
first `--final` run. One heavy job at a time (D73); `python tools/disk_space.py` before each one
(D239: C and E keep at least 10 GB free; nothing on C).

## Decisions taken (Aziz, 2026-11-29: the recommended answers)

| # | Decision |
|---|---|
| D1 | E6 (A / B / C, H3 never run) is part of Sprint 4 |
| D2 | GraphSAGE gets no label as a node feature; labels are training targets only |
| D3 | GraphSAGE and its XGBoost comparator both get 20 Optuna trials (E6 keeps 50 per setting) |
| D4 | GraphSAGE runs in setting C only |
| D5 | The GraphSAGE score does not enter MVAF; it is shown as a challenger |
| D6 | TGN (E18) and the Elliptic replication wait for a later sprint |
| D7 | Rings: at least 3 uids sharing a card, device or address in a 30-day window; email excluded |
| D8 | `torch_geometric` added to `requirements-torch.txt`; a second `.venv-torch` (about 1 GB) on E |

Added after the novelty check (step 0, `research/literature/sprint4_novelty_check.md`): **D250**, a
pre-registered descriptive sensitivity for Vesta's labelling rule. Rings and E6 graph features are
also built from device-only and card + device links, with a count of test frauds linked to an
earlier known fraud by email or billing address. It runs inside the same final runs. Steps 1, 2
and 5 build both variants.

## Steps

| # | Step | Days | Local checks |
|---|---|---|---|
| 0 | Novelty check (Scholar, arXiv, Semantic Scholar, last 12 months) and literature rows; this plan and D249 pushed before any code | 1 | docs test |
| 1 | `features/rings.py` on the setting-C window graph; 10-row unit tests; truncation and label-flip leakage tests | 1.5 | ring tests, `test_leakage.py`, freeze check |
| 2 | Ring development run on validation; threshold chosen as pre-registered | 1 | same |
| 3 | `.venv-torch` with `torch_geometric` in this worktree; HeteroData builder from `build_edges`; strictly temporal sampler; sampler leakage tests | 2 | sampler and leakage tests |
| 4 | GraphSAGE memory and time probe; search spaces logged; 20-trial tuning on validation for both E7 methods | 2 | RAM is the limit (16 GB) |
| 5 | E6 A / B / C development on validation (50 trials per setting) | 1 | none |
| 6 | One review session (new session); frozen configs; `--final` runs of E6, E7, EXP-130, one at a time | 2 | disk check before each run |
| 7 | Dashboard: rings on the Network page, E6 / E7 / ring tables in Model lab, ring badge and challenger score on the Case page, all through `platform_server` (`demo_server.py` stays E20-frozen) | 1.5 | vitest, build |
| 8 | Status note, PR text, compare link | 0.5 | none |

Fallback (pre-registered): if GraphSAGE cannot run within 30 minutes per epoch after the smaller
fanout and 30-day graphs, E7 is reported as not run; E6 and the rings still answer RQ3.
