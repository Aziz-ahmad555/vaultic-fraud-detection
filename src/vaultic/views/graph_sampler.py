"""Strictly temporal neighbourhood sampler for the GraphSAGE view (E7; D249 section 2, D253).

NumPy only (no torch), so the no-future-information guarantee is tested without the torch venv.
The graph is the transaction-entity graph of features/graph.build_edges (entity types card,
email, address, device, uid). Labels are never read: the sampler sees rows, times and entity
keys only (D2 / D249: no label is a node feature).

For a seed transaction at time t (its own entity links are known at scoring time, D249):
  entities  every entity of the seed transaction
  hop 1     for each entity, the FANOUT[0] most recent OTHER transactions with time < t
            (strictly earlier: same-second rows are not history, as D36)
  hop 2     for each hop-1 transaction, up to FANOUT[1] of its entities, in a fixed type order
A GraphSAGE model then embeds each seed entity from its hop-1 transactions (features of past
rows) and their entities (constant inputs), and a head combines the seed's own features with
the mean of its entity embeddings. Nothing at or after t can enter a seed's subgraph.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vaultic.features.graph import build_edges

ENTITY_TYPES = ("card", "email", "address", "device", "uid")
DEFAULT_FANOUT = (10, 5)


@dataclass
class SampledBatch:
    """Index arrays of one batch; *_idx point into the previous level's arrays."""

    seed_row: np.ndarray  # [S] row positions of the seed transactions
    seed_time: np.ndarray  # [S]
    ent_seed_idx: np.ndarray  # [E] which seed each entity belongs to
    ent_node: np.ndarray  # [E] entity node code
    hop1_ent_idx: np.ndarray  # [H1] which entity each hop-1 transaction came from
    hop1_row: np.ndarray  # [H1] row position of the hop-1 transaction
    hop2_hop1_idx: np.ndarray  # [H2] which hop-1 transaction each hop-2 entity belongs to
    hop2_node: np.ndarray  # [H2] entity node code


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated aranges [starts[i], starts[i] + lengths[i]) and the owner i of each."""
    owner = np.repeat(np.arange(len(starts)), lengths)
    offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(starts, lengths) + offset, owner


class TemporalGraph:
    """Transaction-entity graph with per-entity transaction lists sorted by time."""

    def __init__(self, edges: pd.DataFrame, times: np.ndarray):
        edges = edges[edges["type"].isin(ENTITY_TYPES)]
        self.times = np.asarray(times, dtype=np.int64)
        self.nodes = pd.Index(pd.unique(edges["node"]))
        self.node_type = pd.Categorical(
            edges.drop_duplicates("node").set_index("node")["type"].reindex(self.nodes),
            categories=list(ENTITY_TYPES),
        ).codes
        code = self.nodes.get_indexer(edges["node"])
        row = edges["row"].to_numpy(dtype=np.int64)
        t = self.times[row]
        # node -> rows sorted by (time, row)
        order = np.lexsort((row, t, code))
        self.n2r_row = row[order]
        self.n2r_time = t[order]
        counts = np.bincount(code, minlength=len(self.nodes))
        self.n2r_start = np.r_[0, np.cumsum(counts)[:-1]]
        self.n2r_count = counts
        # composite (node, time) key: one searchsorted finds "rows of node before t" for all
        self.span = int(self.times.max()) + 2 if len(self.times) else 2
        self.n2r_key = code[order] * self.span + self.n2r_time
        # row -> nodes in a fixed type order (card, email, address, device, uid)
        tcode = pd.Categorical(edges["type"], categories=list(ENTITY_TYPES)).codes
        order = np.lexsort((code, tcode, row))
        self.r2n_node = code[order]
        rc = np.bincount(row, minlength=len(self.times))
        self.r2n_start = np.r_[0, np.cumsum(rc)[:-1]]
        self.r2n_count = rc

    @classmethod
    def from_frame(cls, df: pd.DataFrame, uid: pd.Series) -> TemporalGraph:
        time = df["TransactionDT"].to_numpy(dtype=np.int64)
        if np.any(np.diff(time) < 0):
            raise ValueError("rows must be sorted by TransactionDT")
        cols = [c for c in df.columns if c != "isFraud"]  # labels are never read (D249)
        frame = df[cols].assign(isFraud=0.0).reset_index(drop=True)
        return cls(build_edges(frame, uid.reset_index(drop=True)), time)

    def sample(self, rows, fanout: tuple[int, int] = DEFAULT_FANOUT) -> SampledBatch:
        rows = np.asarray(rows, dtype=np.int64)
        seed_time = self.times[rows]
        # entities of the seeds (all of them)
        ent_pos, ent_seed_idx = _ranges(self.r2n_start[rows], self.r2n_count[rows])
        ent_node = self.r2n_node[ent_pos]
        # hop 1: per entity, the most recent fanout[0] transactions strictly before the seed time
        t_seed = seed_time[ent_seed_idx]
        start = self.n2r_start[ent_node]
        before = np.searchsorted(self.n2r_key, ent_node * self.span + t_seed, side="left") - start
        take = np.minimum(before, fanout[0])
        pos, hop1_ent_idx = _ranges(start + before - take, take)
        hop1_row = self.n2r_row[pos]
        # hop 2: entities of each hop-1 transaction, up to fanout[1], fixed type order
        n2 = np.minimum(self.r2n_count[hop1_row], fanout[1])
        pos2, hop2_hop1_idx = _ranges(self.r2n_start[hop1_row], n2)
        return SampledBatch(
            seed_row=rows,
            seed_time=seed_time,
            ent_seed_idx=ent_seed_idx,
            ent_node=ent_node,
            hop1_ent_idx=hop1_ent_idx,
            hop1_row=hop1_row,
            hop2_hop1_idx=hop2_hop1_idx,
            hop2_node=self.r2n_node[pos2],
        )
