# Vaultic

**Vaultic: An Adaptive Multi-View Framework for Explainable, Uncertainty-Aware and Drift-Aware
Financial Fraud Detection.**

Vaultic fuses five kinds of fraud evidence (tabular, behavioral, temporal, relational and
anomaly) with Missing-View-Aware Adaptive Fusion (MVAF), evaluated on anonymized e-commerce
transactions released by Vesta for the IEEE-CIS competition, with a strictly time-based split
and no temporal leakage. The full plan is in [`docs/ROADMAP.pdf`](docs/ROADMAP.pdf); working
rules for the repository are in [`CLAUDE.md`](CLAUDE.md).

## Scope and milestones

A solo project; scope (MUST / SHOULD / COULD / DROPPED) is set in [`CLAUDE.md`](CLAUDE.md) and
decision D31 in `research/decisions.md`. Milestones follow the roadmap's M0–M16, re-scoped:

| Milestone | Scope | Status |
|---|---|---|
| FYP-1 app preserved (`legacy/fyp1/`, tag `v1-fyp1`) | done | ✅ Runs, 18 tests passing |
| M0 Repo, CI, DVC, MLflow, literature review, supervisor approval (Phase 0) | MUST | ⏳ Repo, pinned environment, pre-commit, DVC, MLflow, Docker Postgres done; CI written but not yet run on GitHub; literature review and supervisor approval not started |
| M1 Leakage tests, uid chosen, reproducible harness (Phase 1) | MUST | ✅ Exit gate passed |
| M2 Baseline table B1–B6 with CIs (Phase 2) | MUST | ⏳ Tuning and final runs in progress |
| M3 Behavioral view measured (Phase 3) | MUST | ⏳ Feature code and tests done; not yet run on the full data |
| M4 Graph view: graph features + XGBoost (Phase 4); GNN only if time | MUST | ⏳ Heterogeneous entity graph, point-in-time graph features (4.2) and leakage settings A/B/C implemented and unit-tested; not yet run on the full data |
| M5 Temporal (GRU) and anomaly (IsolationForest + autoencoder) views (Phases 5–6) | MUST | ⏳ Anomaly view (global IF, autoencoder, per-uid IF), sequence builder and GRU temporal view (CPU PyTorch in a separate `.venv-torch`) implemented and tested on synthetic data; not yet run on the full data |
| M6 MVAF vs F1–F7 (Phase 7) | MUST | ⏳ MVAF and F1–F7 implemented and unit-tested; out-of-sample view-prediction pipeline (fixed and rolling folds, GRU as a separate .venv-torch step) tested end-to-end on synthetic data; not yet run on real views |
| M7 Calibration, conformal coverage, routing (Phase 8) | MUST | ⏳ Calibration, split/Mondrian/adaptive conformal, routing R1–R4 and the cost-based decision engine (Allow / Monitor / Step-up / Hold / Block, thresholds by validation cost) implemented and unit-tested; not yet run on real scores |
| M8 Explanation faithfulness, research side (Phase 9) | MUST | ⏳ Faithfulness metrics, reason-code library, view contributions, case narrative and DiCE wrapper (immutable features locked) implemented and unit-tested; SHAP runs not started |
| E25 Label-maturity ablation: B5 retrained without the training labels of the last 30 days before validation starts (new experiment) | MUST | ⏳ Config `EXP-125` and harness option `train_label_maturity_days` done and tested on synthetic data; not run (waits for the frozen B5) |
| M12 All tables regenerate from one command (Phase 13) | MUST | ⏳ `make paper-results` skeleton (Table 1, E2); statistics tooling done; planned configs for E3–E15 and E25 (`EXP-103`…`EXP-125`, refused by the harness until ready) |
| M13 Paper 2 submitted, thesis approved, defense rehearsed (Phase 14) | MUST | ⏳ Paper 2 LaTeX skeleton |
| Paper 1: graph leakage (edge vs label leakage, label delay); Elliptic as replication of arXiv 2604.19514 | SHOULD | Not started |
| M9 Drift under delayed labels as a thesis chapter (Phase 10) | SHOULD | ⏳ Drift module (PSI, KS + Holm, score and disagreement drift, ADWIN, Page-Hinkley, label-delay simulator, injected drifts, policies P0–P3 with champion-challenger) implemented and tested on synthetic drifts; not yet run on the real data |
| M10 Platform: FastAPI + PostgreSQL + Redis + Kafka replay with parity test, JWT login (Phase 11; D230 amends D31) | SHOULD | Sprint 3 in progress |
| M11 4-page dashboard (Phase 12) | SHOULD | Not started |
| M14 GraphSAGE / TGN comparison | COULD | Not started |
| M15 LLM investigation copilot | COULD | Not started |
| Paper 3: drift under delayed labels | COULD | Not started |
| M16 Phases 16–17 (adversarial, federated); Papers 4–5; TabPFN; large load test; multi-person usability study | DROPPED | — |

## The five views (D89)

| view | features | missing when |
|---|---|---|
| tabular | B5's features **without** the label-derived ones: raw columns (V-reduced) and label-free point-in-time customer features | never |
| behavioral (customer) | behavioral features + the label-derived customer features (`uid_fraud_known`, `uid_fraud_rate_known`, `uid_n_labels_known`, all label-delayed) | the customer has no earlier transaction |
| relational | graph features in setting C, including label-delayed neighbour fraud rates | no non-hub card or device is shared with another customer (D52) |
| anomaly | forward-chained Isolation Forest, autoencoder and per-customer IF scores (D68) | the training period's first 30 days |
| temporal | XGBoost on the customer's last 20 transactions, flattened (D88; the GRU was not kept) | the customer has no earlier transaction |

The label-derived features sit in the behavioral view because the ablation in
`research/ablation_label_features.md` (D65) showed they carry almost all of B5's margin over plain
GBDTs, and only for customers with history.

Comparators for MVAF and F1–F7:
- **B5**: the strongest single model; it stays in Table 1 (D91).
- **F0**: one XGBoost on all view features concatenated, tuned with B5's budget (D90).

## Layout

```
data/raw/ interim/ features/   IEEE-CIS data (never committed; raw is read-only)
src/vaultic/                   research code: data, features, views, fusion, trust,
                               explain, drift, learning, eval
experiments/configs/           one YAML per experiment (EXP-001.yaml ...)
services/                      api, stream, online_features, db (Phase 11)
dashboard/                     React app (Phase 12)
tests/                         research tests (unit, leakage, parity)
research/                      literature, tables, figures, experiment_log.md
papers/                        paper1, paper2, paper3, thesis
docs/ROADMAP.pdf               Vaultic Research Roadmap
legacy/fyp1/                   FYP-1 Flask app, kept runnable
```

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r legacy/fyp1/requirements.txt
copy .env.example .env   # then fill in the values
```

Put `train_transaction.csv` and `train_identity.csv` from the Kaggle IEEE-CIS Fraud Detection
competition in `data/raw/`. Only the training files are used; the Kaggle test files have no
public labels.

Run the research tests from the repository root with `python -m pytest`.

Before committing: `pre-commit install` once. The hooks (ruff, black, and a check that blocks
data, databases, models and `.env`) use the tools in `.venv`, so commit with it activated.
`requirements.txt` pins the full environment; `legacy/fyp1/requirements.txt` is FYP-1's own list. For FYP-1, see
[`legacy/fyp1/README.md`](legacy/fyp1/README.md).

## Platform (Sprint 3)

A local platform around the demo: PostgreSQL, login with roles, Redis and a Kafka replay with a stream
scorer. It is built for a local demonstration on one machine: no TLS, one node of everything, not hardened
for a network. The full guide is [`docs/PLATFORM.md`](docs/PLATFORM.md); the decisions are D230-D246.

**Requirements:** Docker Desktop (WSL2, disk image on drive E), the project venv, Node for the dashboard,
and a filled-in `.env` (`POSTGRES_PASSWORD`; for login `VAULTIC_AUTH=jwt` and `VAULTIC_JWT_SECRET`; the
test users' passwords `VAULTIC_SEED_PASSWORD_ANALYST1` / `_ADMIN1`). The data files are needed as for the
research code.

**One command:**

```powershell
powershell -File tools/platform.ps1 up        # -Profile db | cache | stream | full (default)
powershell -File tools/platform.ps1 status
powershell -File tools/platform.ps1 down      # data kept; -Wipe deletes the vaultic-* volumes after asking
```

`up` checks the free disk space (D239), starts the compose services and waits for their health checks,
migrates, seeds the test users when their passwords are in `.env`, and starts the API and the dashboard.
It prints the URLs and the user names, never a password. Every compose command runs with `-p vaultic`, so
another compose project on the same machine is never touched. On Linux: `make platform-up`,
`make platform-status`, `make platform-down`.

**Modes:**
- **No Docker:** `uvicorn services.api.demo_server:app` works as before, without login (labelled demo mode).
- **Platform:** the API (`python -m vaultic.infra.serve`) with PostgreSQL records (`VAULTIC_STORE=postgres`),
  login (`VAULTIC_AUTH=jwt`), the Redis cache (`VAULTIC_CACHE=redis`), and the Kafka replay
  (`python -m vaultic.infra.replay`) into the stream scorer (`python -m vaultic.infra.scorer`).

**Proven, not assumed:**
- **Stream parity (D245):** the first 10,000 test-period transactions through Kafka. The stream scorer's
  features match the frozen offline features within 1e-6, and its MVAF and B5 scores match the final
  run's within 1e-12 (`research/tables/platform/stream_parity.json`).
- **No future information:** the scorer's history holds only the rows before the replay and the events
  it has consumed.
  The label curtain was **not exercised** by the parity run (days 151-153 are shorter than the 30-day
  label delay); its guard is covered by the unit tests.
- **CI:** an `integration` job runs the platform tests against real PostgreSQL, Redis and Kafka on every
  push.

**Measured** (one laptop CPU, Docker running, copilot off, one scorer; median of three runs;
`research/tables/platform/bench.json`):

| What | Median of 3 runs |
|---|---|
| Stream end-to-end per event (send to `tx.scored`, 120 events at 1/s) | p50 0.59 s, p95 1.03 s, p99 1.42 s |
| One scorer's throughput (500 events at once) | 1.46 events/s |
| `/api/day-summary` over HTTP: without Redis / with Redis (hit) | p50 6 ms / 3 ms (p95 9 / 3 ms) |
| `/api/alerts` over HTTP: without Redis / with Redis (hit) | p50 497 ms / 21 ms (p95 796 / 31 ms) |
| `/api/network` over HTTP: without Redis / with Redis (hit) | p50 7 ms / 3 ms (p95 10 / 4 ms) |
| `/api/queues` over HTTP: without Redis / with Redis (hit) | p50 135 ms / 7 ms (p95 148 / 10 ms) |
| Login (Argon2id) | p50 114 ms, p95 140 ms |

Machine: Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.9 GB RAM, Windows-10-10.0.26200-SP0; commit `4809b48`. The stream window is the first 620 test-period transactions of day 151; the 10,000-transaction parity run, which also compares every row, ran at about 1 transaction per second.

**Not measured or not claimed:** capacity or scale (the large load test is dropped, D31), more than one
scorer, network latency between machines, and real-time behaviour beyond the numbers above.
