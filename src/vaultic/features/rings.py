"""Fraud-ring module (roadmap 4.5; pre-registered in D249 section 3, details D250 / D251).

For each day d a ring graph is built from the transactions of days d - window .. d - 1 (never
day d itself): uid nodes linked to the non-hub entities they used (card, device, address in the
primary variant; device only, or card + device, in the D250 sensitivity). A ring is a connected
component with at least MIN_UIDS distinct uids.

Ring score = mean of three parts, each rank-normalised on training-day rings:
  fraud_share  known frauds / known labels over every earlier transaction of the ring's uids
               whose label is known by the start of day d (its_time + L <= day start); 0 when
               none is known (D251)
  density      distinct (uid, entity) pairs / (uids x entities)
  growth       uids whose first transaction ever falls in the last GROWTH_DAYS days before d,
               divided by the ring's uids

Hubs (D251): an entity with more distinct uids before the start of day d than the hub threshold
(the training-period 99th percentile per card, applied to every type) is left out for that day.

A transaction on day d gets the features of its uid's ring on day d: r_in_ring (1 / 0), r_score
and r_uids (NaN when the uid is in no ring). Nothing from day d or later, and no label that is
not yet known, enters a ring of day d.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.features.graph import EventIndex, build_edges, fit_hub_thresholds_on_training_period
from vaultic.features.pit import label_cutoff

VARIANTS = {
    "primary": ("card", "device", "address"),
    "device": ("device",),  # D250 (i): device is not named by the labelling rule
    "card_device": ("card", "device"),  # D250 (ii)
}
MIN_UIDS = 3
GROWTH_DAYS = 7
PARTS = ("fraud_share", "density", "growth")
# HR2 inputs as registered (D249 section 3, D258): in a flagged ring, ring score, ring size
RING_FEATURES = ("r_in_ring", "r_score", "r_uids")
HR2_FEATURES = ("r_flagged", "r_score", "r_uids")


def fit_ring_hub_threshold(df: pd.DataFrame, uid: pd.Series, splits) -> float:
    """One hub threshold for every ring entity type: the card threshold of D52, fitted on the
    training-period rows only (D78, D251)."""
    return float(fit_hub_thresholds_on_training_period(df, uid, splits)["card"])


def _day_of(time: np.ndarray) -> np.ndarray:
    return np.asarray(time, dtype=np.int64) // SECONDS_PER_DAY


def daily_rings(
    df: pd.DataFrame,
    uid: pd.Series,
    hub_threshold: float,
    variant: str = "primary",
    label_delay_days: int = 30,
    window_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rings per day for every day that has transactions (rows sorted by TransactionDT).

    Returns (rings, members): rings has one row per (day, ring) with the raw parts; members maps
    (day, ring) to its uids."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
    time = df["TransactionDT"].to_numpy(dtype=np.int64)
    if np.any(np.diff(time) < 0):
        raise ValueError("rows must be sorted by TransactionDT")
    uid = pd.Series(np.asarray(uid).astype(str))
    edges = build_edges(df.reset_index(drop=True), uid)
    ent = edges[edges["type"].isin(VARIANTS[variant])]
    ent_day = _day_of(ent["time"].to_numpy())

    # distinct uids per entity before any cutoff: one event per (entity, uid) at its first time
    pair = ent["node"] + "\x1f" + ent["uid"]
    first_pair = (
        ent.assign(pair=pair)
        .groupby("pair", sort=False)
        .agg(node=("node", "first"), time=("time", "min"))
    )
    uids_per_entity = EventIndex(first_pair["node"].to_numpy(), first_pair["time"].to_numpy())

    labels = EventIndex(uid.to_numpy(), time, df["isFraud"].to_numpy(dtype=float))
    first_seen = pd.Series(time).groupby(uid.to_numpy()).min()

    ring_rows, member_rows = [], []
    for d in np.unique(_day_of(time)):
        in_window = (ent_day >= d - window_days) & (ent_day < d)
        if not in_window.any():
            continue
        w = ent[in_window]
        day_start = int(d) * SECONDS_PER_DAY
        nodes = pd.unique(w["node"])
        n_uids_before = uids_per_entity.count_before(nodes, np.full(len(nodes), day_start))
        keep_nodes = set(nodes[n_uids_before <= hub_threshold])
        w = w[w["node"].isin(keep_nodes)].drop_duplicates(["uid", "node"])
        if w.empty:
            continue
        u_index = pd.Index(pd.unique(w["uid"]))
        e_index = pd.Index(pd.unique(w["node"]))
        a = u_index.get_indexer(w["uid"])
        b = len(u_index) + e_index.get_indexer(w["node"])
        n = len(u_index) + len(e_index)
        comp = connected_components(
            coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False
        )[1]
        uid_comp = pd.Series(comp[: len(u_index)], index=u_index)
        n_uids = uid_comp.value_counts()
        rings = n_uids[n_uids >= MIN_UIDS].index
        if len(rings) == 0:
            continue
        ring_uid = uid_comp[uid_comp.isin(rings)]
        n_ent = pd.Series(comp[len(u_index) :]).value_counts().reindex(rings, fill_value=0)
        n_pairs = pd.Series(comp[a]).value_counts().reindex(rings, fill_value=0)

        members = ring_uid.index.to_numpy()
        cutoff = label_cutoff(np.full(len(members), day_start), label_delay_days)
        per_uid = (
            pd.DataFrame(
                {
                    "ring": ring_uid.to_numpy(),
                    "known": labels.count_before(members, cutoff),
                    "fraud": labels.sum_before(members, cutoff),
                    "new": first_seen.reindex(members).to_numpy()
                    >= (int(d) - GROWTH_DAYS) * SECONDS_PER_DAY,
                }
            )
            .groupby("ring")[["known", "fraud", "new"]]
            .sum()
        )
        uids = n_uids.reindex(rings).to_numpy(dtype=float)
        known = per_uid["known"].reindex(rings).to_numpy(dtype=float)
        fraud = per_uid["fraud"].reindex(rings).to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(known > 0, fraud / known, 0.0)
        ring_rows.append(
            pd.DataFrame(
                {
                    "day": int(d),
                    "ring": rings.to_numpy(),
                    "uids": uids,
                    "entities": n_ent.to_numpy(dtype=float),
                    "known": known,
                    "known_fraud": fraud,
                    "fraud_share": share,
                    "density": n_pairs.to_numpy(dtype=float) / (uids * n_ent.to_numpy()),
                    "growth": per_uid["new"].reindex(rings).to_numpy(dtype=float) / uids,
                }
            )
        )
        member_rows.append(
            pd.DataFrame({"day": int(d), "ring": ring_uid.to_numpy(), "uid": members})
        )
    ring_cols = ["day", "ring", "uids", "entities", "known", "known_fraud", *PARTS]
    rings_df = (
        pd.concat(ring_rows, ignore_index=True) if ring_rows else pd.DataFrame(columns=ring_cols)
    )
    members_df = (
        pd.concat(member_rows, ignore_index=True)
        if member_rows
        else pd.DataFrame(columns=["day", "ring", "uid"])
    )
    return rings_df, members_df


class RankNormaliser:
    """Per score part: the share of training-day rings with a value <= x (D251)."""

    def __init__(self, sorted_values: dict[str, np.ndarray]):
        self.sorted_values = sorted_values

    @classmethod
    def fit(cls, rings: pd.DataFrame, last_train_day: int) -> RankNormaliser:
        if len(rings) and rings["day"].max() > last_train_day:
            raise ValueError(
                f"the ring normaliser is fitted on training-day rings only (day <= "
                f"{last_train_day}); got rings up to day {int(rings['day'].max())}"
            )
        if rings.empty:
            raise ValueError("no training-day rings to fit the normaliser on")
        return cls({p: np.sort(rings[p].to_numpy(dtype=float)) for p in PARTS})

    def transform(self, rings: pd.DataFrame) -> np.ndarray:
        parts = [
            np.searchsorted(v, rings[p].to_numpy(dtype=float), side="right") / len(v)
            for p, v in self.sorted_values.items()
        ]
        return np.mean(parts, axis=0) if parts and len(rings) else np.zeros(len(rings))


def fit_ring_normaliser(
    df: pd.DataFrame, uid: pd.Series, splits, hub_threshold: float, variant: str = "primary",
    label_delay_days: int = 30, window_days: int = 30,
) -> RankNormaliser:  # fmt: skip
    """Normaliser fitted on the rings of training days only (rows selected here from splits)."""
    day = _day_of(df["TransactionDT"].to_numpy())
    train = splits.train.contains(day)
    rings, _ = daily_rings(df[train], pd.Series(np.asarray(uid))[train], hub_threshold, variant,
                           label_delay_days, window_days)  # fmt: skip
    return RankNormaliser.fit(rings, last_train_day=splits.train.last)


def ring_features(
    df: pd.DataFrame,
    uid: pd.Series,
    hub_threshold: float,
    normaliser: RankNormaliser,
    variant: str = "primary",
    label_delay_days: int = 30,
    window_days: int = 30,
    flag_threshold: float | None = None,
) -> pd.DataFrame:
    """r_in_ring, r_score, r_uids for every row of df (rows sorted by TransactionDT); with
    `flag_threshold` (frozen from validation, D252) also r_flagged = r_score >= threshold
    (0 outside rings)."""
    rings, members = daily_rings(df, uid, hub_threshold, variant, label_delay_days, window_days)
    out = pd.DataFrame(
        {"TransactionID": df["TransactionID"].to_numpy(), "r_in_ring": 0.0, "r_score": np.nan,
         "r_uids": np.nan}  # fmt: skip
    )
    if not rings.empty:
        rings = rings.assign(score=normaliser.transform(rings))
        member = members.merge(rings[["day", "ring", "score", "uids"]], on=["day", "ring"])
        key = pd.MultiIndex.from_arrays([member["day"].to_numpy(), member["uid"].to_numpy()])
        member = member.set_index(key)
        rows = pd.MultiIndex.from_arrays(
            [_day_of(df["TransactionDT"].to_numpy()), np.asarray(uid).astype(str)]
        )
        hit = member.reindex(rows)
        found = hit["score"].notna().to_numpy()
        out.loc[found, "r_in_ring"] = 1.0
        out["r_score"] = hit["score"].to_numpy(dtype=float)
        out["r_uids"] = hit["uids"].to_numpy(dtype=float)
    if flag_threshold is not None:
        out["r_flagged"] = (out["r_score"].fillna(-np.inf) >= flag_threshold).astype(float)
    out.index = df.index
    return out
