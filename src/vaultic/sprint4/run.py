"""The Sprint 4 final procedures (D249, D250, D256, D258). Called by sprint4/final.py AFTER its
guards and the pushed FINAL-STARTED row; nothing here may be run outside a final run, except the
pure helpers (tested in tests/test_sprint4_final.py).

  EXP-106-final  E6: settings A / B / C (Holm F-E6), C without g_shared_nonhub, the delay sweep
                 (B, C at L = 0 / 7 / 60), the D250 entity sets, the stored B5 as reference
  EXP-107-final  E7: GraphSAGE (5 seeds, in .venv-torch: sprint4/e7_gnn.py) vs XGBoost on
                 tabular_graph (Holm F-E7: all test rows, D52-available rows), plus the
                 descriptive comparator without the graph label columns (review S2)
  EXP-130-final  rings: HR1 lift (one-sided; transaction and uid-cluster bootstrap), HR2 B5 +
                 ring features vs the stored B5 (Holm F-R), D250 variants, the D250 (3)
                 labelling-rule count, descriptive ring numbers and the lift at L = 0
"""

from __future__ import annotations

import json
import subprocess
import sys
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.paths import CONFIG_DIR, REPO_ROOT

# Dry run (`python -m vaultic.sprint4.run --dev EXP-...`), validation only: rows after the
# validation period are dropped right after loading; validation days 128-143 serve as
# "validation" and 144-150 as "test"; 1 seed, 50 resamples; output under E:/dev-cache. Set only
# by dev_main; never set in a final run.
DEV: dict | None = None
DEV_OUT = Path("E:/dev-cache/tmp/sprint4_dev")

# ---- pure helpers --------------------------------------------------------------------------


def weighted_lift(y: np.ndarray, flagged: np.ndarray, w: np.ndarray) -> float:
    """Fraud rate of flagged rows / fraud rate of all rows, rows weighted by w; NaN if no
    flagged weight."""
    fw = w * flagged
    if fw.sum() == 0 or (w * y).sum() == 0:
        return float("nan")
    return float(((fw * y).sum() / fw.sum()) / ((w * y).sum() / w.sum()))


def lift_bootstrap(y, flagged, groups=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """HR1: lift with a 95% bootstrap CI and the one-sided p for 'lift <= 1' (D249 section 3).
    Rows are resampled, or whole groups (uids) when `groups` is given (cluster bootstrap). A
    resample without flagged rows counts as lift <= 1 (conservative)."""
    y = np.asarray(y, float)
    flagged = np.asarray(flagged, float)
    point = weighted_lift(y, flagged, np.ones(len(y)))
    rng = np.random.default_rng(seed)
    if groups is None:
        codes, n_units = np.arange(len(y)), len(y)
    else:
        codes, uniq = pd.factorize(pd.Series(groups).astype(str))
        n_units = len(uniq)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_units, n_units), minlength=n_units)
        stats[b] = weighted_lift(y, flagged, counts[codes].astype(float))
    finite = stats[np.isfinite(stats)]
    lo, hi = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
    p = float((~np.isfinite(stats) | (stats <= 1)).mean())
    return {"lift": point, "ci_low": float(lo), "ci_high": float(hi), "p_one_sided": p,
            "flagged_rows": int(flagged.sum()), "flagged_frauds": int((flagged * y).sum()),
            "resamples_without_flagged": int((~np.isfinite(stats)).sum())}  # fmt: skip


def linked_to_known_fraud(key, time, y, delay_days: int) -> np.ndarray:
    """D250 (3): per row, whether an earlier fraud with the same key had its label known by
    t - L (its_time + L <= t). Rows with a missing key are False. L > 0, so a row never counts
    itself."""
    if delay_days <= 0:
        raise ValueError("the labelling-rule count uses a positive label delay")
    key = pd.Series(key, dtype=object)
    time = np.asarray(time, dtype=np.int64)
    y = np.asarray(y)
    fr = pd.DataFrame({"key": key, "time": time})[(y == 1) & key.notna().to_numpy()]
    first = fr.groupby("key")["time"].min()
    t_first = key.map(first).to_numpy(dtype=float)  # NaN when the key has no fraud
    return np.nan_to_num(t_first + delay_days * SECONDS_PER_DAY, nan=np.inf) <= time


def email_pair_key(df: pd.DataFrame) -> np.ndarray:
    p = df["P_emaildomain"].astype(object)
    r = df["R_emaildomain"].astype(object)
    key = (p.fillna("").astype(str) + "|" + r.fillna("").astype(str)).to_numpy(dtype=object)
    key[(p.isna() & r.isna()).to_numpy()] = None
    return key


def e6_arms(cfg: dict) -> list[dict]:
    """Every E6 arm: name, tuned config (whose hyperparameters it uses), feature set, dropped
    features (D256: no re-tuning for the sensitivity, sweep and entity-set arms)."""
    s = cfg["settings"]
    arms = [{"name": k, "config": v["config"], "features": v["features"], "drop": []}
            for k, v in s.items()]  # fmt: skip
    arms.append({"name": "C_nohub", "config": s["C"]["config"], "features": s["C"]["features"],
                 "drop": list(cfg["c_without_hub"]["drop_features"])})  # fmt: skip
    for setting, days in cfg["delay_sweep"].items():
        for d in days:
            arms.append({"name": f"{setting}_L{d}", "config": s[setting]["config"],
                         "features": f"b5_graph_{setting}_L{d}", "drop": []})  # fmt: skip
    for es in cfg["entity_sets"]:
        for setting in ("A", "B", "C"):
            arms.append({"name": f"{setting}_{es}", "config": s[setting]["config"],
                         "features": f"b5_graph_{setting}_{es}", "drop": []})  # fmt: skip
    return arms


# ---- shared final-run plumbing -------------------------------------------------------------


def _now() -> str:
    return clock.strftime("%H:%M:%S")


def _load():
    """Splits, merged data, base features, uid series (all days)."""
    from vaultic.data.load import load_merged
    from vaultic.data.splits import load_splits
    from vaultic.data.uid import UID_PATH
    from vaultic.features.pipeline import features_path
    from vaultic.paths import MERGED_PATH

    splits = load_splits()
    df = load_merged(MERGED_PATH)
    base = pd.read_parquet(features_path(splits.uid_variant))
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", splits.uid_variant])
    for other in (base, uids):
        if not np.array_equal(other["TransactionID"].to_numpy(), df["TransactionID"].to_numpy()):
            raise ValueError("feature or uid file not aligned with the merged data")
    if DEV is not None:
        splits, keep = dev_splits(splits, df["TransactionDT"].to_numpy())
        df, base, uids = (x[keep].reset_index(drop=True) for x in (df, base, uids))
    uid = uids[splits.uid_variant].astype(str).set_axis(df.index)
    return splits, df, base, uid


def dev_splits(splits, time):
    """Dry-run splits: validation 128-143, "test" 144-150; rows after day 150 dropped (keep)."""
    from dataclasses import replace

    from vaultic.data.splits import DayRange

    last = splits.validation.last
    keep = (np.asarray(time) // SECONDS_PER_DAY) <= last
    return replace(splits, validation=DayRange(splits.validation.first, last - 7),
                   test=DayRange(last - 6, last)), keep  # fmt: skip


def _attach_kind(base: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Base features + data/features/<kind>_<uid variant>.parquet (as eval/run.load_inputs)."""
    from vaultic.data.splits import load_splits
    from vaultic.features.sets import attach_features
    from vaultic.paths import FEATURES_DIR

    path = FEATURES_DIR / f"{kind}_{load_splits().uid_variant}.parquet"
    extra = pd.read_parquet(path)
    if DEV is not None:  # rows of base were cropped to days <= 150 (an id-aligned prefix)
        extra = extra.iloc[: len(base)].reset_index(drop=True)
    return attach_features(base, extra, kind)


def _model_cfg(config_id: str, features: str, drop, cfg: dict, arm: str) -> dict:
    from vaultic.eval.run import read_config

    tuned = read_config(CONFIG_DIR / f"{config_id}.yaml")
    return {"id": arm, "question": f"{cfg['id']} arm {arm}", "model": tuned["model"],
            "features": features, "seeds": list(cfg["seeds"]), "bootstrap": dict(cfg["bootstrap"]),
            **({"drop_features": list(drop)} if drop else {})}  # fmt: skip


def _run_arm(mcfg, df, base, splits, log):
    """evaluate(final=True) for one arm; returns (result, test scores per seed, test ids)."""
    from vaultic.eval.run import evaluate

    started = clock.perf_counter()
    result, preds, _ = evaluate(mcfg, df, base, splits, final=True)
    test = preds[preds["split"] == "test"]
    scores = [test[f"score_seed{s}"].to_numpy() for s in mcfg["seeds"]]
    log(f"{mcfg['id']}: test PR-AUC {result['test']['pr_auc']['mean']:.4f} "
        f"[{result['test']['pr_auc']['ci_low']:.4f}, {result['test']['pr_auc']['ci_high']:.4f}] "
        f"({clock.perf_counter() - started:.0f} s)")  # fmt: skip
    return result, scores, test["TransactionID"].to_numpy(), test["label"].to_numpy()


def _stored_b5(test_ids: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """The stored Phase 2 B5 test scores (Table 1, EXP-009 final run), aligned to test_ids."""
    from vaultic.sprint4.final import B5_RUN

    p = pd.read_parquet(B5_RUN / "predictions.parquet")
    p = p[p["split"] == ("validation" if DEV is not None else "test")]
    p = p.set_index("TransactionID").reindex(test_ids)
    if p["label"].isna().any() or not np.array_equal(p["label"].to_numpy(), y):
        raise ValueError("stored B5 test predictions do not align with this run's test rows")
    return [p[f"score_seed{s}"].to_numpy() for s in range(5)]


def _paired(y, a, b, boot, label):
    from vaultic.eval.bootstrap import paired_bootstrap
    from vaultic.eval.metrics import pr_auc

    r = paired_bootstrap(y, a, b, pr_auc, n_boot=int(boot["n"]), seed=int(boot["seed"]),
                         label=label)  # fmt: skip
    base_b = float(np.mean([pr_auc(y, s) for s in b]))
    r["relative_diff"] = r["diff"] / base_b if base_b else float("nan")
    return r


def _ci(y, scores, boot, label):
    from vaultic.eval.bootstrap import seed_mean_ci
    from vaultic.eval.metrics import pr_auc

    lo, hi = seed_mean_ci(y, scores, pr_auc, n_boot=int(boot["n"]), seed=int(boot["seed"]),
                          label=label)  # fmt: skip
    return {"mean": float(np.mean([pr_auc(y, s) for s in scores])), "ci_low": lo, "ci_high": hi}


def _holm(rows: dict) -> None:
    from vaultic.eval.bootstrap import holm

    names = list(rows)
    for n, p in zip(names, holm([rows[n]["p_value"] for n in names]), strict=True):
        rows[n]["p_holm"] = p


def _out_dir() -> Path:
    from vaultic.sprint4.final import OUTPUT_DIR

    return DEV["out"] if DEV is not None else OUTPUT_DIR


def _write(name: str, obj: dict, md_lines: list[str]) -> None:
    OUTPUT_DIR = _out_dir()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), "utf-8")
    (OUTPUT_DIR / f"{name}.md").write_text("\n".join(md_lines) + "\n", "utf-8")


def _fmt(r: dict, k="diff") -> str:
    return f"{r[k]:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"


def _logger(run_dir):
    path = run_dir / "progress.log"

    def log(msg):
        line = f"{_now()} {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return log


# ---- E6 ------------------------------------------------------------------------------------


def e6_final(cfg: dict, run_dir, head: str) -> dict:
    from vaultic.features.sets import EXTRA_FEATURES

    log = _logger(run_dir)
    splits, df, base, _ = _load()
    boot = cfg["bootstrap"]
    arms, results, scores, y, ids = e6_arms(cfg), {}, {}, None, None
    for arm in arms:
        (kind,) = EXTRA_FEATURES[arm["features"]]
        b = _attach_kind(base, kind)
        mcfg = _model_cfg(arm["config"], arm["features"], arm["drop"], cfg, arm["name"])
        res, sc, arm_ids, arm_y = _run_arm(mcfg, df, b, splits, log)
        if ids is None:
            ids, y = arm_ids, arm_y
        elif not np.array_equal(ids, arm_ids):
            raise ValueError(f"arm {arm['name']} scored different test rows")
        results[arm["name"]], scores[arm["name"]] = {**res["test"], "kind": kind,
                                                     "features": arm["features"],
                                                     "n_features": res["n_features"]}, sc  # fmt: skip
        del b
    pred = pd.DataFrame({"TransactionID": ids, "label": y})
    for name, sc in scores.items():
        for s, v in zip(cfg["seeds"], sc, strict=True):
            pred[f"{name}_seed{s}"] = v
    pred.to_parquet(run_dir / "predictions.parquet", index=False)

    family = {f"{a}-{b}": _paired(y, scores[a], scores[b], boot, f"E6 {a}-{b}")
              for a, b in cfg["holm_family"]}  # fmt: skip
    _holm(family)
    entity = {es: {f"{a}-{b}": _paired(y, scores[f"{a}_{es}"], scores[f"{b}_{es}"], boot,
                                       f"E6 {es} {a}-{b}")
                   for a, b in cfg["holm_family"]} for es in cfg["entity_sets"]}  # fmt: skip
    c_nohub = _paired(y, scores["C"], scores["C_nohub"], boot, "E6 C - C_nohub")
    b5 = _stored_b5(ids, y)
    b5_ci = _ci(y, b5, boot, "B5 reference")
    vs_b5 = {k: _paired(y, scores[k], b5, boot, f"E6 {k}-B5") for k in ("A", "B", "C")}
    sweep = {k: {"L": 30 if "_L" not in k else int(k.split("_L")[1]),
                 "setting": k[0], **{m: results[k]["pr_auc"][m] for m in ("mean", "ci_low",
                                                                          "ci_high")}}
             for k in results if k in ("B", "C") or "_L" in k}  # fmt: skip
    _sweep_figure(sweep, run_dir)
    out = {"experiment": cfg["id"], "git_commit": head, "test_rows": int(len(y)),
           "test_fraud_rate": float(y.mean()), "arms": results, "holm_family_F_E6": family,
           "entity_sets_D250": entity, "c_minus_c_without_hub": c_nohub,
           "b5_reference": b5_ci, "minus_b5": vs_b5, "delay_sweep": sweep,
           "note": "L varies for the graph features only; B5's label-derived base features keep "
                   "L = 30 (review S3, D258). A and B features are computed from all rows, test "
                   "period included, by their definition (review S4)."}  # fmt: skip
    md = [f"# E6 final (EXP-106-final, run {run_dir.name})", "", out["note"], "",
          "| arm | features | test PR-AUC [95% CI] | ROC-AUC | recall at 1% FPR |",
          "|---|---|---|---|---|"]  # fmt: skip
    for k, r in results.items():
        md.append(f"| {k} | {r['features']} | {r['pr_auc']['mean']:.4f} [{r['pr_auc']['ci_low']:.4f}, "
                  f"{r['pr_auc']['ci_high']:.4f}] | {r['roc_auc']['mean']:.4f} | "
                  f"{r.get('recall_at_1pct_fpr', {}).get('mean', float('nan')):.4f} |")  # fmt: skip
    md += ["", f"B5 (stored, same rows and resamples): {b5_ci['mean']:.4f} "
           f"[{b5_ci['ci_low']:.4f}, {b5_ci['ci_high']:.4f}]", "",
           "## Holm family F-E6 (primary A - C)", "", "| gap | diff [95% CI] | relative | p | p Holm |",
           "|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {k} | {_fmt(r)} | {r['relative_diff']:+.1%} | {r['p_value']:.4f} | {r['p_holm']:.4f} |"
           for k, r in family.items()]  # fmt: skip
    md += ["", "## D250 entity sets (descriptive)", "", "| entity set | gap | diff [95% CI] |",
           "|---|---|---|"]  # fmt: skip
    md += [f"| {es} | {k} | {_fmt(r)} |" for es, g in entity.items() for k, r in g.items()]
    md += ["", f"C - C without g_shared_nonhub (descriptive): {_fmt(c_nohub)}", "",
           "## Minus B5 (descriptive)", ""]  # fmt: skip
    md += [f"- {k} - B5: {_fmt(r)}" for k, r in vs_b5.items()]
    _write("e6_final", out, md)
    log("E6 final done")
    return {"results": "research/tables/sprint4/e6_final.json"}


def _sweep_figure(sweep: dict, run_dir) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUTPUT_DIR = _out_dir()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for setting in ("B", "C"):
        pts = sorted((v["L"], v["mean"], v["ci_low"], v["ci_high"]) for v in sweep.values()
                     if v["setting"] == setting)  # fmt: skip
        L, m, lo, hi = map(np.array, zip(*pts, strict=True))
        ax.errorbar(L, m, yerr=[m - lo, hi - m], marker="o", capsize=3, label=f"setting {setting}")
    ax.set_xlabel("label delay L of the graph features (days)")
    ax.set_ylabel("test PR-AUC (5 seeds, 95% CI)")
    ax.set_xticks([0, 7, 30, 60])
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "e6_delay_sweep.png", dpi=150)
    plt.close(fig)


# ---- E7 ------------------------------------------------------------------------------------


def e7_final(cfg: dict, run_dir, head: str) -> dict:
    from vaultic.sprint4.final import VENVS

    log = _logger(run_dir)
    log("GraphSAGE in .venv-torch (sprint4/e7_gnn.py)")
    py = VENVS[cfg["gnn_venv"]] / "Scripts" / "python.exe"
    import os

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    args = [str(py), "-W", "ignore::FutureWarning", "-m", "vaultic.sprint4.e7_gnn", str(run_dir)]
    subprocess.run(args + (["--dev"] if DEV is not None else []), env=env, check=True)
    gnn = pd.read_parquet(run_dir / "gnn_predictions.parquet")

    splits, df, base, _ = _load()
    boot = cfg["bootstrap"]
    b = _attach_kind(base, "graph")
    comp = cfg["comparator"]
    mcfg = _model_cfg(comp["config"], comp["features"], [], cfg, "xgb")
    res_x, xgb, ids, y = _run_arm(mcfg, df, b, splits, log)
    drop = cfg["descriptive_no_label_comparator"]["drop_features"]
    mcfg = _model_cfg(comp["config"], comp["features"], drop, cfg, "xgb_no_label")
    res_n, xgb_n, ids_n, _ = _run_arm(mcfg, df, b, splits, log)
    if not np.array_equal(ids, ids_n):
        raise ValueError("comparator arms scored different test rows")
    g = gnn[gnn["split"] == "test"].set_index("TransactionID").reindex(ids)
    if g["label"].isna().any() or not np.array_equal(g["label"].to_numpy(), y):
        raise ValueError("GraphSAGE test predictions do not align with the comparator's rows")
    gs = [g[f"score_seed{s}"].to_numpy() for s in cfg["seeds"]]
    avail_all = b["g_shared_nonhub"].to_numpy(dtype=float) > 0
    avail = pd.Series(avail_all, index=df["TransactionID"].to_numpy()).reindex(ids).to_numpy()
    del b

    family = {"all_test_rows": _paired(y, gs, xgb, boot, "E7 H7a"),
              "graph_available_rows": _paired(y[avail], [s[avail] for s in gs],
                                              [s[avail] for s in xgb], boot, "E7 H7b")}  # fmt: skip
    _holm(family)
    desc = {
        "gnn_minus_xgb_no_label": _paired(y, gs, xgb_n, boot, "E7 gnn-xgb_no_label"),
        "xgb_minus_xgb_no_label": _paired(y, xgb, xgb_n, boot, "E7 xgb-xgb_no_label"),
    }
    cis = {"gnn": _ci(y, gs, boot, "gnn"), "xgb": res_x["test"]["pr_auc"],
           "xgb_no_label": res_n["test"]["pr_auc"],
           "gnn_available": _ci(y[avail], [s[avail] for s in gs], boot, "gnn avail"),
           "xgb_available": _ci(y[avail], [s[avail] for s in xgb], boot, "xgb avail")}  # fmt: skip
    pred = pd.DataFrame({"TransactionID": ids, "label": y, "graph_available": avail})
    for s, a, c, n in zip(cfg["seeds"], gs, xgb, xgb_n, strict=True):
        pred[f"gnn_seed{s}"], pred[f"xgb_seed{s}"], pred[f"xgb_no_label_seed{s}"] = a, c, n
    pred.to_parquet(run_dir / "predictions.parquet", index=False)
    info = json.loads((run_dir / "gnn_info.json").read_text("utf-8"))
    out = {"experiment": cfg["id"], "git_commit": head, "test_rows": int(len(y)),
           "available_rows": int(avail.sum()), "pr_auc": cis, "holm_family_F_E7": family,
           "descriptive": desc, "gnn_training": info,
           "xgb_secondary": {k: res_x["test"][k]["mean"] for k in res_x["test"]},
           "note": "GraphSAGE reads no label; the comparator's setting-C graph features include "
                   "delayed-label columns (review S2). xgb_no_label drops those columns with the "
                   "same hyperparameters (descriptive, no tuning)."}  # fmt: skip
    md = [f"# E7 final (EXP-107-final, run {run_dir.name})", "", out["note"], "",
          "| model | rows | test PR-AUC [95% CI] |", "|---|---|---|"]  # fmt: skip
    for k, r in cis.items():
        md.append(f"| {k} | {'available' if 'avail' in k else 'all'} | {r['mean']:.4f} "
                  f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] |")  # fmt: skip
    md += ["", "## Holm family F-E7 (GraphSAGE - XGBoost; primary all test rows, two-sided)", "",
           "| rows | diff [95% CI] | relative | p | p Holm |", "|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {k} | {_fmt(r)} | {r['relative_diff']:+.1%} | {r['p_value']:.4f} | {r['p_holm']:.4f} |"
           for k, r in family.items()]  # fmt: skip
    md += ["", "## Descriptive", ""] + [f"- {k}: {_fmt(r)}" for k, r in desc.items()]
    md += [
        "",
        "Limitations: best GNN epoch at the fixed 6-epoch cap in tuning (D255); hop 2 "
        "takes up to 5 entities in type order, so uid is often not reached (D253, review N3).",
    ]
    _write("e7_final", out, md)
    log("E7 final done")
    return {"results": "research/tables/sprint4/e7_final.json"}


# ---- EXP-130 -------------------------------------------------------------------------------


def _rings_variant(df, uid, splits, variant, cfg, threshold, delay):
    from vaultic.features.rings import (
        daily_rings,
        fit_ring_hub_threshold,
        fit_ring_normaliser,
        ring_features,
    )

    window = cfg["window_days"]
    hub = fit_ring_hub_threshold(df, uid, splits)
    norm = fit_ring_normaliser(df, uid, splits, hub, variant, delay, window)
    rings, _ = daily_rings(df, uid, hub, variant, delay, window)
    feats = ring_features(df, uid, hub, norm, variant, delay, window, flag_threshold=threshold)
    return hub, rings, feats


def e130_final(cfg: dict, run_dir, head: str) -> dict:
    from vaultic.features.rings import HR2_FEATURES
    from vaultic.features.sets import attach_features
    from vaultic.reports.rings_dev import choose_flag_threshold

    log = _logger(run_dir)
    splits, df, base, uid = _load()
    boot = cfg["bootstrap"]
    L = cfg["label_delay_days"]
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    va, te = splits.validation.contains(day), splits.test.contains(day)
    y_all = df["isFraud"].to_numpy(dtype=float)
    y = y_all[te]
    hr1, hr2, desc, feats_by = {}, {}, {}, {}
    b5 = None
    for variant in cfg["variants"]:
        thr = cfg["flag_thresholds"][variant]
        hub, rings, feats = _rings_variant(df, uid, splits, variant, cfg, thr, L)
        again = choose_flag_threshold(feats["r_score"].to_numpy()[va], y_all[va],
                                      min_flagged=cfg["min_flagged"])["threshold"]  # fmt: skip
        if DEV is not None:
            log(f"{variant}: dry-run validation threshold {again} (frozen {thr})")
        elif again is None or not np.isclose(again, thr, rtol=0, atol=1e-12):
            raise ValueError(f"{variant}: validation threshold {again} != frozen {thr}")
        flagged = feats["r_flagged"].to_numpy()[te]
        hr1[variant] = {
            "transactions": lift_bootstrap(y, flagged, None, int(boot["n"]), int(boot["seed"])),
            "uid_cluster": lift_bootstrap(y, flagged, uid.to_numpy()[te], int(boot["n"]),
                                          int(boot["seed"])),
        }  # fmt: skip
        log(f"{variant}: HR1 lift {hr1[variant]['transactions']['lift']:.3f} on "
            f"{int(flagged.sum())} flagged test rows")  # fmt: skip
        test_rings = rings[splits.test.contains(rings["day"].to_numpy())]
        desc[variant] = {
            "hub_threshold": hub,
            "ring_recall": float(y[flagged == 1].sum() / y.sum()),
            "share_test_rows_in_a_ring": float(feats["r_in_ring"].to_numpy()[te].mean()),
            "rings_per_test_day_median": float(test_rings.groupby("day").size().median())
            if len(test_rings) else 0.0,
            "ring_uids_quantiles_test": {str(q): float(test_rings["uids"].quantile(q))
                                         for q in (0.5, 0.9, 0.99, 1.0)} if len(test_rings) else {},
        }  # fmt: skip
        feats_by[variant] = feats
        b = attach_features(base, feats[["TransactionID", *HR2_FEATURES]], "rings")
        mcfg = _model_cfg(cfg["hr2_config"], "b5_rings", [], cfg, f"b5_rings_{variant}")
        res, sc, ids, yy = _run_arm(mcfg, df, b, splits, log)
        if b5 is None:
            b5 = _stored_b5(ids, yy)
            if not np.array_equal(yy, y):
                raise ValueError("HR2 test rows differ from the ring rows")
        hr2[variant] = {**_paired(yy, sc, b5, boot, f"HR2 {variant}"),
                        "b5_rings_pr_auc": res["test"]["pr_auc"]}  # fmt: skip
        del b
    prim = cfg["primary_variant"]
    family = {"HR1": {"p_value": hr1[prim]["transactions"]["p_one_sided"]},
              "HR2": {"p_value": hr2[prim]["p_value"]}}  # fmt: skip
    _holm(family)
    # descriptive: the primary lift at L = 0 (normaliser refitted at L = 0, frozen threshold)
    _, _, f0 = _rings_variant(df, uid, splits, prim, cfg, cfg["flag_thresholds"][prim],
                              cfg["descriptive_lift_delay_days"])  # fmt: skip
    lift0 = lift_bootstrap(y, f0["r_flagged"].to_numpy()[te], None, int(boot["n"]),
                           int(boot["seed"]))  # fmt: skip
    # D250 (3): test frauds vs test legit linked to an earlier known fraud by email or address
    from vaultic.features.graph import _combined_key

    t = df["TransactionDT"].to_numpy()
    lr = cfg["labelling_rule_count"]["label_delay_days"]
    keys = {"email_pair": email_pair_key(df), "address": _combined_key(df, ["addr1", "addr2"])}
    linked = {k: linked_to_known_fraud(v, t, y_all, lr)[te] for k, v in keys.items()}
    linked["either"] = linked["email_pair"] | linked["address"]
    count = {k: {"test_frauds": float(v[y == 1].mean()), "test_legit": float(v[y == 0].mean())}
             for k, v in linked.items()}  # fmt: skip
    pred = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[te], "label": y,
                         "uid": uid.to_numpy()[te]})  # fmt: skip
    for variant, f in feats_by.items():
        for c in ("r_flagged", "r_score", "r_uids"):
            pred[f"{variant}_{c}"] = f[c].to_numpy()[te]
    pred.to_parquet(run_dir / "predictions.parquet", index=False)
    out = {"experiment": cfg["id"], "git_commit": head, "test_rows": int(te.sum()),
           "test_fraud_rate": float(y.mean()), "holm_family_F_R": family, "hr1": hr1,
           "hr2": hr2, "descriptive": desc, "lift_primary_at_L0": lift0,
           "labelling_rule_count_D250": count}  # fmt: skip
    md = [f"# EXP-130 final (run {run_dir.name})", "",
          f"Test fraud rate {y.mean():.4f} on {int(te.sum())} rows. Flag thresholds frozen from "
          "validation (D252) and re-checked.", "",
          "| variant | flagged rows | frauds | HR1 lift [95% CI] | p (one-sided) | uid-cluster CI | "
          "HR2 diff vs B5 [95% CI] | p |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for v in cfg["variants"]:
        a, c, h = hr1[v]["transactions"], hr1[v]["uid_cluster"], hr2[v]
        md.append(f"| {v} | {a['flagged_rows']} | {a['flagged_frauds']} | {a['lift']:.3f} "
                  f"[{a['ci_low']:.3f}, {a['ci_high']:.3f}] | {a['p_one_sided']:.4f} | "
                  f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}] | {_fmt(h)} | {h['p_value']:.4f} |")  # fmt: skip
    md += ["", f"Holm F-R (primary variant): HR1 p {family['HR1']['p_value']:.4f} -> "
           f"{family['HR1']['p_holm']:.4f}; HR2 p {family['HR2']['p_value']:.4f} -> "
           f"{family['HR2']['p_holm']:.4f}", "",
           f"Lift at L = 0 (descriptive): {lift0['lift']:.3f} [{lift0['ci_low']:.3f}, "
           f"{lift0['ci_high']:.3f}] (no flagged test rows gives nan; "
           f"{lift0['flagged_rows']} flagged)", "", "## D250 (3) labelling-rule count (descriptive)", "",
           "The data holds email DOMAINS, not addresses, and addresses are billing regions (D251), "
           "so common domains and regions link most rows: read the fraud-legit difference, not "
           "the level.", "",
           "| link | share of test frauds | share of test legit |", "|---|---|---|"]  # fmt: skip
    md += [f"| {k} | {v['test_frauds']:.3f} | {v['test_legit']:.3f} |" for k, v in count.items()]
    _write("exp130_final", out, md)
    log("EXP-130 final done")
    return {"results": "research/tables/sprint4/exp130_final.json"}


FINAL = {"EXP-106-final": e6_final, "EXP-107-final": e7_final, "EXP-130-final": e130_final}


def dev_main(exp: str) -> None:
    """Dry run of a final procedure on validation only (see DEV)."""
    global DEV
    from vaultic.sprint4.final import load_config

    cfg = {**load_config(exp), "seeds": [0], "bootstrap": {"n": 50, "seed": 0}}
    out = DEV_OUT / exp
    out.mkdir(parents=True, exist_ok=True)
    DEV = {"out": out}
    FINAL[exp](cfg, out, "dev")
    print(f"dry run of {exp} done; output in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--dev":
        raise SystemExit(
            "usage: python -m vaultic.sprint4.run --dev EXP-106-final|EXP-107-final|"
            "EXP-130-final  (final runs go through vaultic.sprint4.final)"
        )
    dev_main(sys.argv[2])
