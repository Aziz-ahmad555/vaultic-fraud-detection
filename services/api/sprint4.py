"""Sprint 4 routes of the platform server (step 7, D249 section 5). demo_server.py stays
E20-frozen, so these are added by platform_server.with_login, like the health route.

  GET /api/rings?time=&L=&variant=     rings of the as-of day (EXP-130-final rule)
  GET /api/sprint4/results             the E6 / E7 / ring final-run tables
  GET /api/sprint4/transactions/{tid}  ring membership and the GraphSAGE challenger score

Only results of the Sprint 4 final runs are served, each labelled with its experiment id. The
rings of day d use transactions of days d - 30 .. d - 1 and labels known by the start of day d
with the registered delay L = 30; another L chosen in the dashboard is reported, not applied
(the rings were not computed for it). The GraphSAGE score is a challenger, not part of the
evaluated MVAF. Files come from `python -m vaultic.sprint4.dashboard_data`; without them the
routes answer 501 and say how to build them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException

DAY = 86_400
REPO = Path(__file__).resolve().parents[2]
CHALLENGER = "GraphSAGE challenger (EXP-107-final), not part of the evaluated MVAF"
MAX_MEMBERS = 25


def _data_dir() -> Path:
    root = Path(os.environ.get("VAULTIC_DATA_DIR") or REPO / "data")
    return root / "interim" / "sprint4_dashboard"


def _missing(what: str):
    raise HTTPException(501, f"{what} are not built: run `python -m vaultic.sprint4.dashboard_data` "
                             "(Sprint 4 step 7).")  # fmt: skip


class Sprint4Data:
    """The built files, read once."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.ok = all((folder / f).exists() for f in
                      ("rings.parquet", "members.parquet", "transactions.parquet", "manifest.json"))  # fmt: skip
        if not self.ok:
            return
        self.manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        self.rings = pd.read_parquet(folder / "rings.parquet")
        members = pd.read_parquet(folder / "members.parquet")
        self.members = {k: g["uid"].astype(str).tolist()
                        for k, g in members.groupby(["variant", "day", "ring"], sort=False)}  # fmt: skip
        self.tx = pd.read_parquet(folder / "transactions.parquet").set_index("TransactionID")


def _f(x) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


def rings_payload(data: Sprint4Data, time: float, L: int, variant: str, limit: int) -> dict:
    m = data.manifest
    variants = list(m["flag_thresholds"])
    if variant not in variants:
        raise HTTPException(422, f"variant must be one of {', '.join(variants)}")
    if not 1 <= limit <= 200:
        raise HTTPException(422, "limit must be 1-200")
    d = int(time // DAY)
    registered = int(m["label_delay_days"])
    first, last = m["test_days"]
    sub = data.rings[(data.rings["variant"] == variant) & (data.rings["day"] == d)]
    sub = sub.sort_values(["score", "uids"], ascending=False)
    rings = []
    for r in sub.head(limit).itertuples(index=False):
        uids = data.members.get((variant, d, r.ring), [])
        rings.append({"id": int(r.ring), "customers": int(r.uids), "entities": int(r.entities),
                      "knownLabels": int(r.known), "knownFrauds": int(r.known_fraud),
                      "fraudShare": _f(r.fraud_share), "density": _f(r.density),
                      "growth": _f(r.growth), "score": _f(r.score), "flagged": bool(r.flagged),
                      "members": uids[:MAX_MEMBERS], "membersTotal": len(uids)})  # fmt: skip
    note = None
    if L != registered:
        note = (f"Ring scores use the registered label delay L = {registered} days; the selected "
                f"L = {L} is not applied to rings.")  # fmt: skip
    if not first <= d <= last:
        note = f"Rings are served for test days {first}-{last} only."
    return {"day": d, "variant": variant, "variants": variants, "primaryVariant": m["primary_variant"],
            "labelDelayDays": registered, "delayNote": note,
            "flagThreshold": float(m["flag_thresholds"][variant]),
            "ringsToday": int(len(sub)), "flaggedToday": int(sub["flagged"].sum()),
            "source": m["rings_run"], "rings": rings}  # fmt: skip


def transaction_payload(data: Sprint4Data, tid: int) -> dict:
    if tid not in data.tx.index:
        raise HTTPException(404, "not a test-period transaction of the Sprint 4 final runs")
    row = data.tx.loc[tid]
    rings = {}
    for v in data.manifest["flag_thresholds"]:
        score = _f(row[f"{v}_r_score"])
        rings[v] = {"inRing": score is not None, "flagged": bool(row[f"{v}_r_flagged"] == 1),
                    "score": score, "customers": None if score is None
                    else int(row[f"{v}_r_uids"])}  # fmt: skip
    return {"transaction": int(tid), "gnnScore": _f(row["gnn_score"]), "gnnLabel": CHALLENGER,
            "gnnSource": data.manifest["gnn_run"], "rings": rings,
            "ringSource": data.manifest["rings_run"],
            "primaryVariant": data.manifest["primary_variant"]}  # fmt: skip


def results_payload(tables: Path) -> dict:
    files = {"e6": "e6_final.json", "e7": "e7_final.json", "rings": "exp130_final.json"}
    missing = [f for f in files.values() if not (tables / f).exists()]
    if missing:
        raise HTTPException(501, f"Sprint 4 result files are missing: {', '.join(missing)}")
    return {k: json.loads((tables / f).read_text("utf-8")) for k, f in files.items()}


def add_sprint4(app, folder: Path | None = None, tables: Path | None = None) -> None:
    data = Sprint4Data(folder or _data_dir())
    tables = tables or REPO / "research" / "tables" / "sprint4"

    def rings(time: float, L: int = 30, variant: str = "primary", limit: int = 30):
        if not data.ok:
            _missing("Ring files")
        return rings_payload(data, time, L, variant, limit)

    def results():
        return results_payload(tables)

    def transaction(tid: int):
        if not data.ok:
            _missing("Ring and challenger files")
        return transaction_payload(data, tid)

    app.add_api_route("/api/rings", rings, methods=["GET"])
    app.add_api_route("/api/sprint4/results", results, methods=["GET"])
    app.add_api_route("/api/sprint4/transactions/{tid}", transaction, methods=["GET"])
