# Sprint 4 pre-registration: E6 graph leakage, E7 GraphSAGE, fraud rings (D249)

**Status: PRE-REGISTERED as D249 (2026-11-29), approved by Aziz** (the recommended answers to
the eight Sprint 4 decisions, accepted as given). Logged and pushed before any Sprint 4 code is
written or run. Implementation details that this document leaves open are logged as their own
decision entry before the code that needs them runs, and before any result exists. Nothing here
touches the test period except through the final-run guards (D108-D115, as used by stage 2,
D164).

Sources: roadmap 4.3 (GNN), 4.4 (leakage study), 4.5 (fraud-ring module); D31 (scope: GNN is
COULD), D34 / D50 / D51 / D52 / D78 / D79 (graph features, setting C, availability, hub
thresholds), D60 / D82 (real-data leakage tests), D73 (one heavy job at a time), D89 (views),
D120 / D122 / D143 (E5 graph-drift finding: windowing is tested only under Paper 1's own
pre-registration), D239 (drives), D243 (lean workflow).

---

## 0. Protocol shared by every experiment here

- **Splits** (splits.yaml, fixed fold): models train on days 1-120; every choice
  (hyperparameters, early stopping, epochs, ring thresholds) is made on validation days
  128-150; test days 151-182 are scored once, by a `--final` run. No experiment here uses the
  calibrate_views / calibrate_fused slices for anything but what they already serve.
- **Point in time:** a transaction at time t sees only edges of transactions strictly before t
  (exact TransactionDT; same-second rows are not history, as D36). A label is usable at t only
  if its_time + L <= t, L = 30 days unless the sweep says otherwise. Hub thresholds and every
  encoder are fitted on training days only (D78).
- **Statistics:** 5 seeds (0-4) wherever a model is trained; 1,000-resample bootstrap 95% CIs
  on the test period; paired bootstrap on the same resamples for every "A beats B"; two-sided
  p; Holm within each family named below; effect sizes (difference, relative difference). PR-AUC
  is primary; ROC-AUC and recall at 1% FPR are secondary and get no hypothesis.
- **Equal tuning budget** inside each comparison (stated per experiment).
- **Frozen configs and guards:** each final run gets a frozen config (status frozen-final),
  hashed with its code, data files and library versions into a freeze record; clean tree on
  the frozen commit, origin check, O_EXCL lock, FINAL-STARTED pushed before anything is scored.
- **One review session** (D243) in a new session before the first `--final` run of this sprint;
  one final run per experiment; a re-run needs a logged reason.
- **Honest reporting:** a failed hypothesis is reported as failed; nothing is re-designed after
  the test period is seen.
- **Scope of novelty claims:** GraphSAGE, GNNs on IEEE-CIS, dense-subgraph / ring detection and
  temporal-evaluation pitfalls are prior work (to be cited after the novelty check, step 0 of
  the plan). The claims below are limited to (a) separating label leakage from edge leakage on
  the IEEE-CIS heterogeneous entity graph under a 30-day label delay, with CIs, and (b) a
  prospective, label-delayed evaluation of ring flags.

---

## 1. E6 (EXP-106): graph leakage settings A / B / C (RQ3, H3; Paper 1 core)

**Settings** (features/graph.py, unchanged definitions): A = all edges + all labels;
B = all edges + labels known by t - L; C = edges before t + labels known by t - L (30-day
window for components and communities). Hub thresholds (and so `g_shared_nonhub`) only in C
(D79); A and B use the same feature columns minus that one, and C is also run without it as a
labelled sensitivity so the column set does not differ.

**Model:** XGBoost on B5 features + the setting's graph features (feature set b5_graph),
**tuned per setting with Optuna, 50 trials** on validation (same search space as E5, D99).
Training rows days 1-120, test days 151-182.

**Hypotheses (Holm family F-E6, three comparisons):**
- **H3a (primary):** PR-AUC(A) > PR-AUC(C).
- **H3b:** PR-AUC(A) > PR-AUC(B) (label leakage).
- **H3c:** PR-AUC(B) > PR-AUC(C) (edge, i.e. future-structure, leakage).

**Label-delay sweep (descriptive, no hypothesis, no Holm):** settings B and C at
L = 0, 7, 30, 60 days, the same tuned hyperparameters per setting (no re-tuning), 5 seeds,
bootstrap CIs only. Reported as a figure of PR-AUC vs L.

**Also reported:** PR-AUC of B5 alone on the same rows and resamples (from the frozen Table 1),
so the A/B/C gaps can be read against the no-graph baseline.

---

## 2. E7 (EXP-107): GraphSAGE vs graph features + XGBoost, setting C (RQ1/RQ3)

**GraphSAGE design fixed now:**
- Heterogeneous graph (PyTorch Geometric HeteroData): transaction nodes and entity nodes of the
  types in features/graph.py (card, email, address, device, uid); edges transaction-entity,
  each carrying the transaction's TransactionDT.
- **Strictly temporal neighbourhoods:** for a transaction at t, the sampler sees only edges with
  time < t. The transaction's own entity links are known at scoring time and are used as the
  seeds: the model embeds each of the transaction's entities from its neighbourhood strictly
  before t (2 hops: entity -> earlier transactions -> their entities), and a head combines the
  transaction's own features with the mean of its entity embeddings. A transaction never sees
  its own event in the graph, nor any same-second or later row.
- **Node inputs:** transaction nodes carry the tabular view's features (D89: label-free); entity
  nodes carry a constant input plus their type. **No label is ever a node feature** (decision
  D2): labels are training targets only, so no delay masking per seed is needed. Consequence,
  stated in the paper: for the GNN, settings A and B do not differ, and E7 runs in setting C
  only (decision D4).
- 2 SAGE layers, fanout 10 / 5 to start, float32, CPU (`.venv-torch`, torch 2.14.1+cpu plus
  torch_geometric, decision D8). Weighted binary cross-entropy; early stopping on validation
  PR-AUC. No SMOTE, no resampling of legit rows unless chosen on validation and logged first.
- Masked score: the GNN still scores every row in E7 (no fusion here); the D52 availability rule
  defines the secondary subgroup below.

**Comparator:** XGBoost on the tabular view's features + the setting-C graph features. Both
methods get **20 Optuna trials** on validation (decision D3: 50 GNN trials do not fit the
laptop; the comparator is re-tuned at 20 so the budget is equal). Search spaces are logged
before tuning starts.

**Hypothesis (Holm family F-E7, two comparisons):**
- **H7a (primary):** PR-AUC(GraphSAGE) differs from PR-AUC(features + XGBoost), all test rows
  (two-sided; no direction is claimed in advance).
- **H7b:** the same comparison on test rows with non-hub relational evidence (D52 availability).

**Not in scope:** the GraphSAGE score does not enter MVAF or any frozen Paper 2 result
(decision D5); TGN (E18) and the Elliptic replication wait for a later sprint (decision D6).
**Fallback (fixed now):** if one epoch takes more than 30 minutes or the run exceeds memory
after the fanout is reduced to 5 / 3 and graphs are cut to 30-day windows, E7 is reported as
not run, with the measured cost; E6 and the rings still answer RQ3.

---

## 3. EXP-130: fraud-ring module, prospective evaluation (roadmap 4.5)

**Ring definition (decision D7, as the roadmap):** on the setting-C 30-day window graph before
day d (built as features/graph.py builds components), using only card, device and address
entities (email excluded as a hub; hub entities above the training-period thresholds
excluded), a **ring** is a connected component with **at least 3 distinct uids** sharing a
card, device or address within the window.

**Ring score:** the mean of three parts, each rank-normalised to [0, 1] on the training period:
known-fraud share (labels known by d - L), density (edges / possible uid-entity edges), and
growth (new uids in the last 7 days / uids in the window). A ring is **flagged** when its score
is at least a threshold chosen on validation days 128-150 (the threshold that maximises lift
with at least 50 flagged validation transactions; ties to the higher threshold).

**Hypotheses (Holm family F-R, two):**
- **HR1 (primary):** for test transactions on day d whose uid belongs to a ring flagged from data
  before day d, the fraud rate is higher than the test fraud rate: lift > 1, with a one-sided
  bootstrap p (transactions resampled; also reported with uids resampled as a cluster
  bootstrap).
- **HR2:** B5 + ring features (in-flagged-ring flag, ring score, ring size, computed as above)
  beats B5 on test PR-AUC, paired bootstrap; XGBoost with B5's frozen hyperparameters plus
  5 seeds (no extra tuning, so no budget difference).

**Also reported (descriptive):** share of test fraud inside earlier-flagged rings (ring recall),
number and size of rings per day, and the lift at L = 0 for reference. Ring flags are
deterministic, so HR1 has one run with bootstrap CIs; HR2 uses seeds 0-4.

---

## 4. Leakage tests required before any result (CLAUDE.md rule 12)

- Ring features and GNN inputs pass truncation (delete rows after t, values at or before t
  unchanged) and label-flip (shuffle future labels, nothing at t changes) on the hand-made and
  the real-data samples, as D60 / D82.
- GNN sampler: for a sample of seeds, every sampled edge has time < the seed's t; deleting all
  rows after t leaves the sampled subgraphs and the scores at t unchanged.

## 5. What the dashboard may show

Only results from these runs, labelled with their experiment IDs; the GraphSAGE score is
labelled "challenger, not part of the evaluated MVAF"; rings are shown as of a chosen date with
the label delay applied.
