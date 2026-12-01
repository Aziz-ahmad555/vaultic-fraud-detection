# Sprint 5 novelty check (plan step 0, D260 section 3)

2026-12-01, web search only (three queries); the papers below were seen through their abstracts
and search summaries, **not read in full**. Read each one before Paper 1 cites it or makes a claim
against it.

## Prior work to cite

| Work | What it already shows | Consequence for Sprint 5 |
|---|---|---|
| Padhi et al. 2021, "Tabular Transformers for Modeling Multivariate Time Series" (arXiv 2011.01843); Altman 2021, synthetic card data | TabFormer data and its use as a sequence benchmark | Data are synthetic; cite the generator, claim nothing about real banks |
| Khaleghpour & McKinney 2026, "Leakage Safe Graph Features for Interpretable Fraud Detection in Temporal Transaction Networks" (arXiv 2603.06632) | Graph features computed on the full graph use future edges and inflate metrics; restricts features to edges seen up to each timestep with a strict time split | **Edge leakage (our B vs C) is published as a phenomenon.** Our claim is limited to separating it from label leakage, under a label delay, with CIs, on two datasets |
| ATLAS (arXiv 2509.20339) | Lag-aware label propagation: a node receives only labels available at scoring time | **Label-delay masking of graph labels is published practice.** Our claim is the measured size of label leakage vs edge leakage, not the masking idea |
| Re-evaluation of GNNs on Elliptic (arXiv 2604.19514) | Transductive / full-graph training as leakage channels on Elliptic; MLPs can beat GNNs under strict inductive evaluation | Already the Elliptic reference in CLAUDE.md; consistent with Sprint 4's E7 (graph features + XGBoost beat GraphSAGE) |
| Intel / NVIDIA GNN reference workflows on TabFormer (vendor blogs) | GNN pipelines on TabFormer's card-merchant graph; split protocols not stated in the snippets (Intel reports 0.94 AUCPR) | Possible example of an A/B-like setup; check their split code before saying so |
| Dal Pozzolo et al. 2015/2018 (credit card fraud, concept drift, verification latency) | Delayed feedback in fraud; handling delayed labels separately | E13's label-delay framing is not new |
| Label-free proxy monitoring under delayed ground truth (arXiv 2604.15740, 2604.17836) | PSI > 0.2 as the common practitioner threshold; label-free monitoring when labels are delayed | E13's question is close to these; no head-to-head PSI vs ADWIN under delay was found, but the search was shallow |

## What remains defensible as new (to be re-checked before writing)

1. The decomposition on the same model, features and seeds: A (all labels) vs B (all edges, delayed
   labels) vs C (strictly temporal), with paired bootstrap CIs and Holm, on IEEE-CIS (Sprint 4)
   and on a second, synthetic transaction-entity graph (TabFormer) with a different entity structure.
2. E13: a measured comparison of label-free (PSI, KS, score PSI, two-view disagreement) and
   label-based (ADWIN, Page-Hinkley) detectors on injected drifts under L = 0 / 7 / 30 / 60, with
   false alarms per observed day. Modest; the closest prior work is the proxy-monitoring papers above.

No "first" claim is made anywhere (wording rules).

Sources: [arXiv 2603.06632](https://arxiv.org/html/2603.06632v1),
[arXiv 2509.20339](https://arxiv.org/pdf/2509.20339), [arXiv 2604.19514](https://arxiv.org/html/2604.19514),
[arXiv 2011.01843](https://arxiv.org/pdf/2011.01843),
[Intel GNN blog](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Enhanced-Fraud-Detection-Using-Graph-Neural-Networks-with-Intel/post/1524316),
[NVIDIA blog](https://developer.nvidia.com/blog/optimizing-fraud-detection-in-financial-services-with-graph-neural-networks-and-nvidia-gpus/),
[Dal Pozzolo et al. 2015](https://boracchi.faculty.polimi.it/docs/2015_04_Credit_Card_Fraud_Detection_DalPozzolo_Boracchi_Caelen_Alippi_Bontempi.pdf),
[arXiv 2409.10111](https://arxiv.org/html/2409.10111v1), [arXiv 2604.15740](https://arxiv.org/pdf/2604.15740),
[arXiv 2604.17836](https://arxiv.org/pdf/2604.17836).
