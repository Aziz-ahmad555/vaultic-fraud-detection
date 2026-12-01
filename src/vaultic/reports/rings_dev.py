"""Sprint 4 step 2: ring development run, VALIDATION ONLY (D249 section 3, D250, D251).

Run:  python -m vaultic.reports.rings_dev

Rows after the validation period's last day are dropped before anything is built, so the test
period (days 151-182) is never read into a ring, a threshold or a number here. For each variant
(primary card / device / address; D250 device; card + device):

  1. hub threshold (training days, D251) and rank normaliser (training-day rings, D251)
  2. ring features for every row of days 1-150
  3. flag threshold on validation days 128-150 by D249's rule: the r_score threshold with the
     highest lift (fraud rate of flagged validation transactions / validation fraud rate) among
     thresholds flagging at least MIN_FLAGGED transactions; ties go to the higher threshold
  4. descriptive development numbers: ring counts and sizes, share of validation rows in a ring,
     lift and fraud recall at the chosen threshold, and lift by ring size

Development numbers only: no hypothesis is tested here. Writes
research/tables/rings/rings_dev.json and research/tables/rings/rings_dev.md.
"""

from __future__ import annotations

import json
import time as clock

import numpy as np
import pandas as pd

from vaultic.data.load import SECONDS_PER_DAY

MIN_FLAGGED = 50
SIZE_BINS = [3, 10, 100, 1000, np.inf]
SIZE_LABELS = ["3-9", "10-99", "100-999", "1000+"]


def choose_flag_threshold(score, label, min_flagged: int = MIN_FLAGGED) -> dict:
    """D249: the threshold on score with the highest lift among those flagging at least
    `min_flagged` rows; ties go to the higher threshold. NaN scores are never flagged.

    The lift's denominator is the fraud rate of ALL rows passed (in a ring or not)."""
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=float)
    base = label.mean()
    ok = ~np.isnan(score)
    s, y = score[ok], label[ok]
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    # one candidate per distinct score: flag every row with score >= it
    last_of_value = np.r_[s[1:] != s[:-1], True]
    flagged = np.arange(1, len(s) + 1)[last_of_value]
    frauds = np.cumsum(y)[last_of_value]
    thresholds = s[last_of_value]
    eligible = flagged >= min_flagged
    if not eligible.any() or base == 0:
        return {"threshold": None, "flagged": 0, "lift": None}
    lift = np.where(eligible, frauds / flagged / base, -np.inf)
    best = lift.max()
    i = int(np.flatnonzero(lift == best)[0])  # first = highest threshold (scores descending)
    return {
        "threshold": float(thresholds[i]),
        "flagged": int(flagged[i]),
        "frauds": int(frauds[i]),
        "lift": float(best),
    }


def _variant_report(df, uid, splits, variant, delay, window) -> dict:
    from vaultic.features.rings import (
        daily_rings,
        fit_ring_hub_threshold,
        fit_ring_normaliser,
        ring_features,
    )

    started = clock.perf_counter()
    hub = fit_ring_hub_threshold(df, uid, splits)
    norm = fit_ring_normaliser(df, uid, splits, hub, variant, delay, window)
    rings, _ = daily_rings(df, uid, hub, variant, delay, window)
    feats = ring_features(df, uid, hub, norm, variant, delay, window)
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    val = splits.validation.contains(day)
    y = df["isFraud"].to_numpy(dtype=float)[val]
    f = feats[val]
    in_ring = f["r_in_ring"].to_numpy() == 1
    choice = choose_flag_threshold(f["r_score"].to_numpy(), y)
    base = float(y.mean())

    val_rings = rings[splits.validation.contains(rings["day"].to_numpy())]
    by_size = {}
    size_bin = pd.cut(f["r_uids"], SIZE_BINS, right=False, labels=SIZE_LABELS)
    for lab in SIZE_LABELS:
        m = (size_bin == lab).to_numpy()
        by_size[lab] = {
            "val_rows": int(m.sum()),
            "frauds": int(y[m].sum()),
            "lift": float(y[m].mean() / base) if m.any() else None,
        }
    flagged = (
        np.zeros(len(y), bool)
        if choice["threshold"] is None
        else (f["r_score"].to_numpy() >= choice["threshold"])
    )
    return {
        "hub_threshold": hub,
        "rings_per_validation_day_median": float(val_rings.groupby("day").size().median()),
        "ring_uids_quantiles_validation": {
            str(q): float(val_rings["uids"].quantile(q)) for q in (0.5, 0.9, 0.99, 1.0)
        },
        "validation_rows": int(len(y)),
        "validation_fraud_rate": base,
        "share_validation_rows_in_a_ring": float(in_ring.mean()),
        "lift_any_ring": float(y[in_ring].mean() / base) if in_ring.any() else None,
        "flag": choice,
        "fraud_recall_flagged": float(y[flagged].sum() / y.sum()) if y.sum() else None,
        "lift_by_ring_size": by_size,
        "seconds": round(clock.perf_counter() - started, 1),
    }


def main() -> None:
    from vaultic.data.load import load_merged
    from vaultic.data.splits import load_splits
    from vaultic.data.uid import UID_PATH
    from vaultic.features.graph import GRAPH_INPUT_COLUMNS
    from vaultic.features.rings import VARIANTS
    from vaultic.paths import MERGED_PATH, REPO_ROOT

    splits = load_splits()
    df = load_merged(MERGED_PATH, columns=GRAPH_INPUT_COLUMNS)
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", splits.uid_variant])
    if not (uids["TransactionID"].to_numpy() == df["TransactionID"].to_numpy()).all():
        raise ValueError("uids.parquet is out of date; rerun python -m vaultic.data.uid")
    keep = (df["TransactionDT"].to_numpy() // SECONDS_PER_DAY) <= splits.validation.last
    df = df[keep].reset_index(drop=True)
    uid = uids[splits.uid_variant][keep].reset_index(drop=True).astype(str)
    assert (df["TransactionDT"] // SECONDS_PER_DAY).max() <= splits.validation.last  # no test rows

    delay, window = splits.label_delay_days, 30
    report = {
        "note": "development, validation only (days 128-150); test period never loaded",
        "label_delay_days": delay,
        "window_days": window,
        "min_flagged": MIN_FLAGGED,
        "variants": {},
    }
    for variant in VARIANTS:
        report["variants"][variant] = _variant_report(df, uid, splits, variant, delay, window)
        print(variant, json.dumps(report["variants"][variant]["flag"]), flush=True)

    out = REPO_ROOT / "research" / "tables" / "rings"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rings_dev.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = [
        "# Ring development run (validation only, D249 / D250 / D251)",
        "",
        "Development numbers on validation days 128-150; the test period was not loaded. "
        "No hypothesis is tested here.",
        "",
        "| variant | in a ring | lift (any ring) | threshold | flagged | lift (flagged) | "
        "fraud recall | median ring uids | largest ring |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in report["variants"].items():
        fl = r["flag"]
        thr = "none" if fl["threshold"] is None else f"{fl['threshold']:.4f}"
        lift_flag = "n/a" if fl["lift"] is None else f"{fl['lift']:.2f}"
        lift_any = "n/a" if r["lift_any_ring"] is None else f"{r['lift_any_ring']:.2f}"
        recall = "n/a" if r["fraud_recall_flagged"] is None else f"{r['fraud_recall_flagged']:.3f}"
        q = r["ring_uids_quantiles_validation"]
        lines.append(
            f"| {name} | {r['share_validation_rows_in_a_ring']:.3f} | {lift_any} | {thr} | "
            f"{fl['flagged']} | {lift_flag} | {recall} | {q['0.5']:.0f} | {q['1.0']:.0f} |"
        )
    lines += ["", "Lift by ring size (validation rows in a ring of that size):", ""]
    lines += ["| variant | " + " | ".join(SIZE_LABELS) + " |", "|---|" + "---|" * len(SIZE_LABELS)]
    for name, r in report["variants"].items():
        cells = []
        for lab in SIZE_LABELS:
            b = r["lift_by_ring_size"][lab]
            cells.append("-" if b["lift"] is None else f"{b['lift']:.2f} ({b['val_rows']} rows)")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (out / "rings_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'rings_dev.md'}")


if __name__ == "__main__":
    main()
