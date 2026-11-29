"""E6 graph-feature files for the leakage settings, the D250 entity sets and the delay sweep
(D249 section 1, D250, D256). Uses features/graph.build_graph_features unchanged.

  python -m vaultic.features.graph_settings <kind> [<kind> ...]
  python -m vaultic.features.graph_settings --list

Each kind writes data/features/<kind>_<uid variant>.parquet (+ .json); the harness attaches it
for feature set b5_<kind with - replaced by _> (features/sets.py). Setting C, entity set primary,
L = 30 is the existing file graph_<uid variant>.parquet (feature set b5_graph / b5_graph_C); it
is never rebuilt here.

  graph-A, graph-B                    primary entity set, L = 30, no g_shared_nonhub (D79)
  graph-{A,B,C}-{device,card_device}  D250 entity sets, L = 30, no g_shared_nonhub
  graph-B-L{0,7,60}                   delay sweep, setting B, no g_shared_nonhub
  graph-C-L{0,7,60}                   delay sweep, setting C, with g_shared_nonhub (hub
                                      thresholds fitted on the training period, as graph_<uid>)

An entity set keeps only its entity columns before the graph is built, so the dropped types
give no edges, no degree / fraud-rate features and no two-hop paths, and components and
communities use uid plus the kept types among card / device (graph.COMPONENT_TYPES). The
dropped types' feature columns are removed from the file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vaultic.features.graph import (
    EMAIL_COLUMNS,
    ENTITY_COLUMNS,
    FEATURE_TYPES,
    build_graph_features,
    fit_hub_thresholds_on_training_period,
)

ENTITY_SETS = {
    "primary": FEATURE_TYPES,
    "device": ("device",),  # D250 (i): not named by Vesta's labelling rule
    "card_device": ("card", "device"),  # D250 (ii): only partly free of the rule
}
SWEEP_DAYS = (0, 7, 60)  # L = 30 is the primary file of each setting


def _kinds() -> dict[str, tuple[str, str, int]]:
    """kind -> (setting, entity set, label delay days)."""
    kinds = {"graph-A": ("A", "primary", 30), "graph-B": ("B", "primary", 30)}
    for setting in ("A", "B", "C"):
        for es in ("device", "card_device"):
            kinds[f"graph-{setting}-{es}"] = (setting, es, 30)
    for setting in ("B", "C"):
        for days in SWEEP_DAYS:
            kinds[f"graph-{setting}-L{days}"] = (setting, "primary", days)
    return kinds


GRAPH_KINDS = _kinds()


def with_hub_feature(kind: str) -> bool:
    """g_shared_nonhub only in setting C with the primary entity set (D79, D256)."""
    setting, entity_set, _ = GRAPH_KINDS[kind]
    return setting == "C" and entity_set == "primary"


def restrict_entities(df: pd.DataFrame, entity_set: str) -> pd.DataFrame:
    """Drop the entity columns of the types outside `entity_set`."""
    keep = ENTITY_SETS[entity_set]
    cols = {"card": ENTITY_COLUMNS["card"], "address": ENTITY_COLUMNS["address"],
            "device": ENTITY_COLUMNS["device"], "email": EMAIL_COLUMNS}  # fmt: skip
    drop = [c for t, cs in cols.items() if t not in keep for c in cs if c in df]
    return df.drop(columns=drop)


def dropped_type_columns(columns, entity_set: str) -> list[str]:
    keep = ENTITY_SETS[entity_set]
    gone = [t for t in FEATURE_TYPES if t not in keep]
    return [c for c in columns if any(c.endswith(f"_{t}") for t in gone)]


def build_kind(df: pd.DataFrame, uid: pd.Series, kind: str, splits, window_days: int = 30):
    setting, entity_set, delay = GRAPH_KINDS[kind]
    thresholds = None
    if with_hub_feature(kind):
        thresholds = fit_hub_thresholds_on_training_period(df, uid, splits)  # training rows only
    sub = restrict_entities(df, entity_set)
    feats = build_graph_features(sub, uid, setting, delay, window_days, hub_thresholds=thresholds)
    return feats.drop(columns=dropped_type_columns(feats.columns, entity_set)), thresholds


def main() -> None:
    import argparse
    import json
    import time as clock

    from vaultic.data.load import load_merged
    from vaultic.data.splits import load_splits
    from vaultic.data.uid import UID_PATH
    from vaultic.features.graph import GRAPH_INPUT_COLUMNS
    from vaultic.paths import FEATURES_DIR, MERGED_PATH

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kinds", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--max-day", type=int, default=None, help="timing check on days <= N")
    args = parser.parse_args()
    if args.list or not args.kinds:
        print("\n".join(f"{k}: setting {s}, {e}, L = {d}" for k, (s, e, d) in GRAPH_KINDS.items()))
        return
    unknown = [k for k in args.kinds if k not in GRAPH_KINDS]
    if unknown:
        raise SystemExit(f"unknown kinds {unknown}; see --list")
    splits = load_splits()
    variant = splits.uid_variant
    df = load_merged(MERGED_PATH, columns=GRAPH_INPUT_COLUMNS)
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", variant])
    if not (uids["TransactionID"].to_numpy() == df["TransactionID"].to_numpy()).all():
        raise ValueError("uids.parquet is out of date; rerun python -m vaultic.data.uid")
    uid = uids[variant]
    if args.max_day is not None:
        keep = (df["TransactionDT"].to_numpy() // 86400) <= args.max_day
        df, uid = df[keep], uid[keep]
    for kind in args.kinds:
        out = FEATURES_DIR / f"{kind}_{variant}.parquet"
        if out.exists() and args.max_day is None:
            print(f"{out.name} exists, skipped")
            continue
        started = clock.perf_counter()
        feats, thresholds = build_kind(df, uid, kind, splits)
        setting, entity_set, delay = GRAPH_KINDS[kind]
        info = {"kind": kind, "setting": setting, "entity_set": entity_set,
                "label_delay_days": delay, "window_days": 30, "hub_thresholds": thresholds,
                "rows": len(feats), "features": int(feats.shape[1] - 1),
                "seconds": round(clock.perf_counter() - started, 1),
                "nan_share": {c: round(float(np.isnan(feats[c].to_numpy(float)).mean()), 4)
                              for c in feats.columns if c != "TransactionID"}}  # fmt: skip
        print(json.dumps({k: v for k, v in info.items() if k != "nan_share"}), flush=True)
        if args.max_day is None:
            feats.to_parquet(out, index=False)
            out.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
