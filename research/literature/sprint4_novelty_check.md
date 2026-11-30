# Sprint 4 novelty check (plan step 0, D249)

Done 2026-11-29, before any Sprint 4 code. Method: web searches (general web, arXiv) for the last
12 months and older anchor papers, full-text reading of the four closest arXiv papers, and the
IEEE-CIS competition's Data Description thread read in a browser. Google Scholar and Semantic
Scholar were not queried directly, so this check is not exhaustive. It must be repeated before
Paper 1 is submitted (roadmap novelty checklist).

## Finding that affects Sprint 4: the IEEE-CIS labelling rule

The competition's Data Description thread on Kaggle (discussion 101203, the labelling-logic reply
linked there as #588953) gives Vesta's rule, read on 2026-11-29. In paraphrase:
- a transaction with a reported chargeback on the card is fraud;
- **later transactions directly linked to it by user account, email address or billing address
  are labelled fraud too;**
- a transaction with nothing reported within 120 days is legit; unreported fraud is labelled legit,
  which Vesta judges a negligible share.

Consequence: part of what graph features and ring flags "detect" on IEEE-CIS is the labelling rule
itself. A later transaction that shares an email or billing address with a confirmed fraud is
fraud by construction. This holds even when the features are strictly point-in-time and
label-delayed (D249), because the rule acts on the labels, not on the features. It bears on:
- E6: if the A − C and B − C gaps appear on the test period, their size would be partly a product of the
  labelling rule, so they must not be read as a general GNN-evaluation effect without the Elliptic
  replication.
- EXP-130 (HR1): the lift of rings built through billing addresses partly restates the rule. Device
  and card links are not in the rule.
- E7: does NOT affect both methods equally (corrected after the pre-final review, D258). The
  XGBoost comparator (tabular_graph) keeps the setting-C graph fraud-rate features, which read
  labels known by t - 30 days, including labels the rule propagates through email and address;
  GraphSAGE reads no label at all (D249 section 2). H7a therefore compares a label-free GNN with
  features that include delayed labels. A descriptive comparator arm without the graph
  fraud-rate features (D258) separates the two.

The uid reconstruction (card1 + addr1 + D1-derived day) also relies on the billing address, so the
rule touches the customer view too (stated limitation, D18).

A student repository (HALO, below) points out the same rule and its leakage risk. So the rule is
publicly known, and we cannot claim it as our finding.

## Closest work and what remains new

| Work | Data | What it does | Overlap with Sprint 4 |
|---|---|---|---|
| Maganti, arXiv 2604.19514 (Apr 2026) | Elliptic | Temporal split; GraphSAGE trained transductively vs inductively (F1 about 0.29 vs 0.69, 10 seeds); Random Forest on raw features beats inductive GraphSAGE (F1 0.82); shuffled edges do not hurt | Edge/structure leakage on Elliptic; no label-leakage arm; no label delay; no rings. Planned replication target (CLAUDE.md) |
| Khaleghpour & McKinney, arXiv 2603.06632 (Feb 2026) | Elliptic | Graph features (degree, PageRank, HITS, k-core, two-hop) on a causal subgraph, temporal split; graph features add little over transaction features | Close to E5/E6 setting C as a method; edge leakage only; no label arm, no label delay, no IEEE-CIS |
| Nayebi Kerdabadi et al. (ATLAS), arXiv 2509.20339 (Sep 2025) | Proprietary (Capital One) | Time-respecting directed graph, inductive GraphSAGE, lag-aware label propagation (a neighbour label counts only after its adjudication time); label propagation adds about 2 AUC points | Same safeguards as setting C and our label delay; no A/B/C ablation; data not public |
| Lin et al. (H2GB), arXiv 2407.10916 (2024/25) | IEEE-CIS-G among 9 graphs | Heterogeneous IEEE-CIS graph (12 node types), temporal 80/10/10 split; GraphSAGE about as good as their model (F1 about 31.5) | GraphSAGE on a temporal IEEE-CIS graph already exists: E7's model is not new |
| AWS ML blog posts (SageMaker + DGL, RGCN) | IEEE-CIS | Heterogeneous graph, RGCN, transductive and inductive inference | Industry example of a GNN on IEEE-CIS; the setup to cite as typical practice |
| TH-GCL, IEEE Xplore 11127042 | IEEE-CIS | Temporal heterogeneous graph contrastive learning; train months 1-4, test 5-6; beats TGN in AUC-PR | Temporal IEEE-CIS GNN with TGN: relevant to E18 later |
| HALO repository (student project, not peer-reviewed) | IEEE-CIS | Points out the labelling rule as entity leakage and asks for latency-honest evaluation | Same concern as above; cite as prior awareness, verify before citing |
| Hamilton et al., GraphSAGE (NeurIPS 2017) | — | Inductive neighbourhood sampling | The model used in E7 |
| Dou et al., CARE-GNN (CIKM 2020); Liu et al., PC-GNN (WWW 2021) | YelpChi, Amazon | Fraud GNNs (camouflage, imbalance) | Typical fraud-GNN baselines; not temporal |
| Hooi et al., FRAUDAR (KDD 2016); Li et al., FlowScope (AAAI 2020) | Social / bank transfers | Dense-subgraph and flow-based ring detection | Ring detection is not new |
| Neo4j developer blog, temporal graph modelling | — | Connected components that include only events up to their timestamp, with component size, density, fraud ratio as features | Close to our ring construction (industry, not peer-reviewed) |
| arXiv 2512.19061 | Industry | Large-scale graph clustering of hard- and soft-linked components for collaborative fraud | Ring detection by clustering; unsupervised |
| Poursafaei et al. (NeurIPS 2022); Huang et al., TGB (NeurIPS 2023) | Temporal graphs | Evaluation pitfalls and benchmarks for temporal graph learning | Background for Paper 1's protocol |

**Still new, narrowly (as D249 claims):**
1. On IEEE-CIS, an A / B / C ablation that separates label leakage from edge leakage under a 30-day
   label delay, with 5 seeds, CIs and Holm. None of the papers above separates the two arms. They
   are either on Elliptic (2604.19514, 2603.06632), or proprietary without the ablation (ATLAS).
   **New angle to state:** on IEEE-CIS the label arm interacts with a known entity-based
   labelling rule, which the paper must report as a dataset-specific threat.
2. A prospective, label-delayed evaluation of ring flags (rings flagged before day d scored on
   fraud after d). Not found. It is weaker than it looks because of the labelling rule (above).

**Not new (do not claim):** GraphSAGE on IEEE-CIS; time-respecting sampling and lag-aware labels
(ATLAS); causal graph features (2603.06632); ring / dense-subgraph detection.

## Open for Aziz

Whether to add a labelled sensitivity for the labelling rule (for example, rings and graph
features built only from links the rule does not use: device and card), logged as its own
decision before any code. The D249 hypotheses would not change.

## Sources

- https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203 (Data Description; labelling logic at #588953)
- https://arxiv.org/abs/2604.19514
- https://arxiv.org/abs/2603.06632
- https://arxiv.org/abs/2509.20339
- https://arxiv.org/abs/2407.10916
- https://aws.amazon.com/blogs/machine-learning/detecting-fraud-in-heterogeneous-networks-using-amazon-sagemaker-and-deep-graph-library
- https://ieeexplore.ieee.org/document/11127042/
- https://github.com/ahnafwolfy007/HALO-Entity-Leakage-Fraud-Detection
- https://arxiv.org/pdf/2008.08692 (CARE-GNN); https://arxiv.org/pdf/2105.11346 (PC-GNN)
- https://bhooi.github.io/papers/fraudar_kdd16.pdf; https://ojs.aaai.org/index.php/AAAI/article/view/5906 (FlowScope)
- https://neo4j.com/blog/developer/mastering-fraud-detection-temporal-graph/
- https://arxiv.org/abs/2512.19061
- https://arxiv.org/abs/2207.10128 (Poursafaei et al.); https://arxiv.org/abs/2307.01026 (TGB)
