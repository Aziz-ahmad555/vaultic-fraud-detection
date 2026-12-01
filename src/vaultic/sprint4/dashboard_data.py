"""Sprint 4 step 7: the files the dashboard serves for rings and the GraphSAGE challenger.

    python -m vaultic.sprint4.dashboard_data

Reads only the finished final runs and the frozen ring settings; no model is trained and no
threshold is chosen here (D249 section 5: the dashboard shows only results of these runs).

Writes data/interim/sprint4_dashboard/:
  rings.parquet         one row per (variant, test day, ring): size, raw parts, score, flagged
  members.parquet       (variant, day, ring, uid)
  transactions.parquet  per test transaction: GraphSAGE mean score over seeds 0-4 (EXP-107-final)
                        and the ring features of EXP-130-final per variant
  manifest.json         source runs, label delay, hub threshold, flag thresholds

The rings of day d use transactions of days d - 30 .. d - 1 and labels known by the start of
day d with L = 30 (features/rings.py), with the hub threshold and score normaliser fitted on
training days and the flag thresholds frozen from validation (D251, D252), exactly as in
EXP-130-final. The ring features recomputed here must equal the stored EXP-130-final ones for
every test row, or nothing is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.paths import REPO_ROOT

RUNS = REPO_ROOT / "experiments" / "runs"
E7_RUN = RUNS / "EXP-107-final" / "20261201-022513-465109"
RINGS_RUN = RUNS / "EXP-130-final" / "20261201-051041-666509"
VARIANTS = ("primary", "device")  # card_device flags the same test rows as primary
FEATURES = ("r_flagged", "r_score", "r_uids")


def out_dir() -> Path:
    from vaultic.paths import DATA_DIR

    return Path(DATA_DIR) / "interim" / "sprint4_dashboard"


def gnn_scores(pred: pd.DataFrame) -> pd.DataFrame:
    """Mean GraphSAGE score over the seeds of the E7 final predictions, per transaction."""
    cols = sorted(c for c in pred.columns if c.startswith("gnn_seed"))
    if not cols:
        raise ValueError("no gnn_seed columns in the E7 predictions")
    return pd.DataFrame({"TransactionID": pred["TransactionID"].to_numpy(),
                         "gnn_score": pred[cols].to_numpy(dtype=float).mean(axis=1)})  # fmt: skip


def scored_rings(rings: pd.DataFrame, normaliser, threshold: float, days) -> pd.DataFrame:
    """The rings of `days` with their score (rank-normalised parts) and the frozen flag."""
    keep = rings[np.isin(rings["day"].to_numpy(), list(days))].copy()
    keep["score"] = normaliser.transform(keep) if len(keep) else np.zeros(0)
    keep["flagged"] = keep["score"] >= threshold
    return keep.reset_index(drop=True)


def check_same(stored: pd.DataFrame, fresh: pd.DataFrame, variant: str) -> None:
    """The recomputed ring features must equal EXP-130-final's for every test row."""
    if not np.array_equal(stored["TransactionID"].to_numpy(), fresh["TransactionID"].to_numpy()):
        raise ValueError(f"{variant}: test rows differ from EXP-130-final")
    for c in FEATURES:
        a = stored[f"{variant}_{c}"].to_numpy(dtype=float)
        b = fresh[c].to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"{variant}: {c} differs from EXP-130-final")


def main() -> None:
    import yaml

    from vaultic.features.rings import (
        daily_rings,
        fit_ring_hub_threshold,
        fit_ring_normaliser,
        ring_features,
    )
    from vaultic.sprint4.run import _load

    cfg = yaml.safe_load((RINGS_RUN / "config.yaml").read_text("utf-8"))
    L, window = int(cfg["label_delay_days"]), int(cfg["window_days"])
    splits, df, _base, uid = _load()
    del _base
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    te = splits.test.contains(day)
    test_days = range(splits.test.first, splits.test.last + 1)
    stored = pd.read_parquet(RINGS_RUN / "predictions.parquet")
    hub = fit_ring_hub_threshold(df, uid, splits)
    all_rings, all_members = [], []
    tx = stored[["TransactionID"]].copy()
    for variant in VARIANTS:
        thr = float(cfg["flag_thresholds"][variant])
        norm = fit_ring_normaliser(df, uid, splits, hub, variant, L, window)
        rings, members = daily_rings(df, uid, hub, variant, L, window)
        feats = ring_features(df, uid, hub, norm, variant, L, window, flag_threshold=thr)
        check_same(stored, feats[te].reset_index(drop=True), variant)
        r = scored_rings(rings, norm, thr, test_days).assign(variant=variant)
        m = members[np.isin(members["day"].to_numpy(), list(test_days))].assign(variant=variant)
        all_rings.append(r)
        all_members.append(m)
        for c in FEATURES:
            tx[f"{variant}_{c}"] = stored[f"{variant}_{c}"].to_numpy()
        print(f"{variant}: {len(r)} ring-days on test days, {int(r['flagged'].sum())} flagged",
              flush=True)  # fmt: skip
    gnn = gnn_scores(pd.read_parquet(E7_RUN / "predictions.parquet"))
    tx = tx.merge(gnn, on="TransactionID", how="left", validate="one_to_one")
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(all_rings, ignore_index=True).to_parquet(out / "rings.parquet", index=False)
    pd.concat(all_members, ignore_index=True).to_parquet(out / "members.parquet", index=False)
    tx.to_parquet(out / "transactions.parquet", index=False)
    manifest = {
        "rings_run": f"EXP-130-final/{RINGS_RUN.name}",
        "gnn_run": f"EXP-107-final/{E7_RUN.name}",
        "label_delay_days": L,
        "window_days": window,
        "hub_threshold": hub,
        "flag_thresholds": {v: float(cfg["flag_thresholds"][v]) for v in VARIANTS},
        "primary_variant": cfg["primary_variant"],
        "test_days": [splits.test.first, splits.test.last],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    print(f"written to {out}", flush=True)


if __name__ == "__main__":
    main()
