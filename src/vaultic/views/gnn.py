"""GraphSAGE view for E7 (D249 section 2, D253, D254). Needs .venv-torch (torch + torch_geometric).

Subgraphs come from views/graph_sampler.TemporalGraph (strictly before t, no labels). For a seed
transaction s with entities E(s):
  x_u      tabular-view features of a transaction u (label-free, D89), preprocessed with
           statistics fitted on training rows only (TxPreprocessor)
  layer 1  each hop-1 transaction u:  h1_u = ReLU(A x_u + B mean_{e' in hop2(u)} t(e'))
           t(e) is a learned embedding of the entity's TYPE (entity nodes carry no other input)
  layer 2  each seed entity e of type k:  h2_e = ReLU(C_k t(e) + D_k mean_{u in hop1(e)} h1_u)
           (per-type weights: heterogeneous GraphSAGE; an entity with no earlier transaction
           aggregates nothing, i.e. 0)
  head     logit = MLP([A' x_s, mean_{e in E(s)} h2_e])
Weighted binary cross-entropy (pos_weight = legit / fraud on the training rows); early stopping
on validation PR-AUC. Labels are used only as training targets.
"""

from __future__ import annotations

import time as clock
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.utils import scatter

from vaultic.eval.metrics import pr_auc
from vaultic.views.graph_sampler import ENTITY_TYPES, SampledBatch, TemporalGraph


class TxPreprocessor:
    """Training-row statistics only: clip to the 0.1% / 99.9% quantiles, standardise, fill NaN
    with 0 (the training mean), and append a missing-indicator per column that has any missing
    value on the training rows (D254)."""

    def fit(self, X: np.ndarray) -> TxPreprocessor:
        X = np.asarray(X, dtype=np.float64)
        self.lo = np.nanquantile(X, 0.001, axis=0)
        self.hi = np.nanquantile(X, 0.999, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.mean = np.nanmean(Xc, axis=0)
        sd = np.nanstd(Xc, axis=0)
        self.sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        self.has_missing = np.isnan(X).any(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        miss = np.isnan(X[:, self.has_missing])
        Z = (np.clip(X, self.lo, self.hi) - self.mean) / self.sd
        Z = np.nan_to_num(Z, nan=0.0)
        return np.hstack([Z, miss]).astype(np.float32)


@dataclass
class GnnParams:
    hidden: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    dropout: float = 0.1
    batch_size: int = 1024
    max_epochs: int = 6
    patience: int = 2
    fanout: tuple[int, int] = (10, 5)


class SageView(nn.Module):
    def __init__(self, d_in: int, hidden: int, dropout: float):
        super().__init__()
        k = len(ENTITY_TYPES)
        self.type_emb = nn.Embedding(k, hidden)
        self.enc_hop = nn.Linear(d_in, hidden)
        self.nb_hop = nn.Linear(hidden, hidden, bias=False)
        self.self_ent = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(k))
        self.nb_ent = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(k))
        self.enc_seed = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, t: dict[str, torch.Tensor]) -> torch.Tensor:
        n_seed, n_ent, n_hop1 = len(t["x_seed"]), len(t["ent_type"]), len(t["x_hop1"])
        # layer 1: hop-1 transactions from their own features and their entities' types
        h2_types = self.type_emb(t["hop2_type"])
        nb1 = scatter(h2_types, t["hop2_hop1_idx"], dim=0, dim_size=n_hop1, reduce="mean")
        h1 = self.drop(torch.relu(self.enc_hop(t["x_hop1"]) + self.nb_hop(nb1)))
        # layer 2: seed entities from their earlier transactions, per-type weights
        nb2 = scatter(h1, t["hop1_ent_idx"], dim=0, dim_size=n_ent, reduce="mean")
        te = self.type_emb(t["ent_type"])
        h_ent = torch.zeros(n_ent, te.shape[1])
        for k in range(len(ENTITY_TYPES)):
            m = t["ent_type"] == k
            if m.any():
                h_ent[m] = torch.relu(self.self_ent[k](te[m]) + self.nb_ent[k](nb2[m]))
        pooled = scatter(h_ent, t["ent_seed_idx"], dim=0, dim_size=n_seed, reduce="mean")
        z = torch.cat([self.enc_seed(t["x_seed"]), self.drop(pooled)], dim=1)
        return self.head(z).squeeze(1)


def to_tensors(b: SampledBatch, X: np.ndarray, g: TemporalGraph) -> dict[str, torch.Tensor]:
    """Batch index arrays -> tensors; features of seeds and hop-1 rows from X."""
    long = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))  # noqa: E731
    return {
        "x_seed": torch.from_numpy(X[b.seed_row]),
        "x_hop1": torch.from_numpy(X[b.hop1_row]),
        "ent_type": long(g.node_type[b.ent_node]),
        "ent_seed_idx": long(b.ent_seed_idx),
        "hop1_ent_idx": long(b.hop1_ent_idx),
        "hop2_type": long(g.node_type[b.hop2_node]),
        "hop2_hop1_idx": long(b.hop2_hop1_idx),
    }


@torch.no_grad()
def predict(model, g, X, rows, params: GnnParams) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), params.batch_size * 4):
        b = g.sample(rows[i : i + params.batch_size * 4], params.fanout)
        out.append(torch.sigmoid(model(to_tensors(b, X, g))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_gnn(
    g: TemporalGraph,
    X: np.ndarray,
    y: np.ndarray,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    params: GnnParams,
    seed: int,
    max_batches: int | None = None,
    log=print,
) -> tuple[SageView, dict]:
    """Train on train_rows, early-stop on validation PR-AUC; returns the best model and history.
    `max_batches` limits batches per epoch (timing probes only)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SageView(X.shape[1], params.hidden, params.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    pos = float(y[train_rows].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train_rows) - pos) / max(pos, 1)))
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(params.max_epochs):
        model.train()
        started = clock.perf_counter()
        order = rng.permutation(train_rows)
        n_batches = 0
        for i in range(0, len(order), params.batch_size):
            rows = np.sort(order[i : i + params.batch_size])
            t = to_tensors(g.sample(rows, params.fanout), X, g)
            loss = loss_fn(model(t), torch.from_numpy(y[rows].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            n_batches += 1
            if max_batches is not None and n_batches >= max_batches:
                break
        train_s = clock.perf_counter() - started
        started = clock.perf_counter()
        score = pr_auc(y[val_rows], predict(model, g, X, val_rows, params))
        history.append({"epoch": epoch, "val_pr_auc": score, "train_seconds": train_s,
                        "val_seconds": clock.perf_counter() - started,
                        "batches": n_batches})  # fmt: skip
        log(f"epoch {epoch}: val PR-AUC {score:.4f} ({train_s:.0f} s train)")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= params.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_pr_auc": best, "epochs": history}
