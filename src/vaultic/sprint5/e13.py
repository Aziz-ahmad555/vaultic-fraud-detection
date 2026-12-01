"""E13 (EXP-113; D260 section 2, D263): drift detectors x label delays x injected drifts on
IEEE-CIS (anonymized e-commerce transactions released by Vesta for the IEEE-CIS competition).

  python -m vaultic.sprint5.e13 dev       design run: rows of days <= 150 only (test never read),
                                          monitoring days 128-150, injections from day 139
  python -m vaultic.sprint5.final --exp EXP-113-final     monitoring days 128-182, injections from
                                          day 155 (D260), behind the final-run guards

Champion: B5 (EXP-009 hyperparameters, feature set b5) refitted per seed on days 1-120. Step
one: parity, every seed model must reproduce the stored EXP-009 run's validation scores within
1e-6, else the run stops. Anomaly view: GlobalIsolationForest (200 trees, seed s) on the same
b5 matrix, legit training rows (views/anomaly.py). Both scores are rank-normalised on training
rows; two-view disagreement = |r_B5 - r_IF| / 2 (the std of two values, as fusion/mvaf).

Scenarios (drift/inject.py; from the start day, fraud rows only): none; amount_shift (ProductCD
W x 3); new_email_domain (every fraud row's P_emaildomain, appended as a new category so every
other code is unchanged); velocity_mimicry (the 8 B5 velocity columns uid_n_* / uid_amt_sum_*
copied from a same-day legitimate row, seed s). Base features are rebuilt with the
point-in-time pipeline on the injected data (encoders fitted on days 1-120, unchanged); uids are
the stored ones (a customer stays the same customer).

Detectors (daily, monitored days first..last; D44 thresholds; reference days 91-120):
  feature_psi    alarm if any b5 input feature has PSI > 0.2 (trailing 7 days vs reference)
  feature_ks     alarm if any b5 numeric input has Holm-adjusted KS p < 0.05 (same windows)
  score_psi      PSI of the champion's scores > 0.2 (same windows)
  disagreement   DisagreementMonitor (k = 3) on the trailing 7-day mean vs reference daily means
  adwin / page_hinkley    on the matured 0/1 error stream (errors at the seed model's F1
                 threshold chosen on days 147-150, the calibrate_fused slice, D53), fed from the
                 deploy day 121, labels arriving L = 0 / 7 / 30 / 60 days after the transaction
Scoring: delay = first alarm on or after the start day minus the start day (none by the last
day = missed); false alarms per observed day = alarms before the start / pre-start days (and,
for the no-injection scenario, alarms on all monitored days / monitored days). No 6-month
extrapolation (D260).
"""

from __future__ import annotations

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.paths import CONFIG_DIR, RESEARCH_DIR

OUTPUT_DIR = RESEARCH_DIR / "tables" / "sprint5"
DEV_OUT = Path("E:/dev-cache/tmp/sprint5_dev")
VELOCITY_COLUMNS = [f"uid_{k}_{w}" for k in ("n", "amt_sum") for w in ("1h", "24h", "7d", "30d")]
LABEL_FREE = ("feature_psi", "feature_ks", "score_psi", "disagreement")
LABEL_BASED = ("adwin", "page_hinkley")
SCENARIOS = ("none", "amount_shift", "new_email_domain", "velocity_mimicry")
PARITY_TOL = 1e-6


def _main_runs() -> Path:
    from vaultic.sprint4.final import MAIN_CHECKOUT

    return MAIN_CHECKOUT / "experiments" / "runs"


MAIN_RUNS = _main_runs()  # EXP-200-final lives in the main checkout's runs folder (review B1)


def _bundle() -> Path:
    from vaultic.paths import INTERIM_DIR

    return INTERIM_DIR / "demo_final_bundle.parquet"


BUNDLE = _bundle()


def check_mvaf_inputs() -> str:
    """Metadata only, no test rows (review B1): EXP-200-final is on record and the stored bundle's
    test-data sidecar names that run. Called before FINAL-STARTED and again before reading."""
    from vaultic.eval.posthoc_guard import SIDECAR, require_final_on_record

    run = require_final_on_record(runs_dir=MAIN_RUNS)
    side = BUNDLE.with_name(BUNDLE.name + SIDECAR)
    if not BUNDLE.exists() or not side.exists():
        raise RuntimeError(f"{BUNDLE} or its {SIDECAR} sidecar is missing")
    if json.loads(side.read_text("utf-8")).get("final_run") != run.name:
        raise RuntimeError(f"{BUNDLE.name} was not built from EXP-200-final run {run.name}")
    return run.name


# ---- data and models ------------------------------------------------------------------------


def load(last_day: int):
    """Merged data, stored uids, splits; rows of days <= last_day only (dev: 150)."""
    from vaultic.data.load import load_merged
    from vaultic.data.splits import load_splits
    from vaultic.data.uid import UID_PATH
    from vaultic.paths import MERGED_PATH

    splits = load_splits()
    df = load_merged(MERGED_PATH)
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", splits.uid_variant])
    if not np.array_equal(uids["TransactionID"].to_numpy(), df["TransactionID"].to_numpy()):
        raise ValueError("uids.parquet not aligned with the merged data")
    keep = (df["day"] <= last_day).to_numpy()
    df, uids = df[keep].reset_index(drop=True), uids[keep].reset_index(drop=True)
    return df, uids[splits.uid_variant], splits


def base_features(df: pd.DataFrame, uid: pd.Series, splits) -> pd.DataFrame:
    """The B5 base features of the (possibly injected) data (features/pipeline.py)."""
    from vaultic.features.pipeline import build_features, fit_encoders

    train = splits.train.contains(df["day"])
    enc = fit_encoders(df[train], uid[train])
    return build_features(df, uid, enc, splits.label_delay_days)


def inject(scenario: str, df: pd.DataFrame, base: pd.DataFrame, uid, splits, start_day: int,
           seed: int, cfg: dict):  # fmt: skip
    """(injected df, injected base features, changed rows) for one scenario."""
    from vaultic.drift import inject as inj

    if scenario == "none":
        return df, base, np.array([], dtype=int)
    if scenario == "amount_shift":
        a = cfg["drifts"]["amount_shift"]
        out, d = inj.amount_shift(df, a["product"], float(a["factor"]), start_day)
        return out, base_features(out, uid, splits), d.rows
    if scenario == "new_email_domain":
        cats = df["P_emaildomain"].cat.categories
        out, d = inj.new_email_domain(df, start_day)
        out["P_emaildomain"] = pd.Categorical(
            out["P_emaildomain"], categories=[*cats, inj.NEW_DOMAIN]
        )  # appended: every existing code unchanged
        return out, base_features(out, uid, splits), d.rows
    if scenario == "velocity_mimicry":  # only rows from the start day can change (or donate)
        late = np.flatnonzero(df["day"].to_numpy() >= start_day)
        joined = pd.concat([df[["day", "isFraud"]], base[VELOCITY_COLUMNS]], axis=1).iloc[late]
        moved, d = inj.velocity_mimicry(joined.reset_index(drop=True), start_day,
                                        VELOCITY_COLUMNS, seed=seed)  # fmt: skip
        b = base.copy()
        b.iloc[late, [b.columns.get_loc(c) for c in VELOCITY_COLUMNS]] = moved[
            VELOCITY_COLUMNS
        ].to_numpy()
        return df, b, late[d.rows]
    raise ValueError(scenario)


def b5_matrix(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    from vaultic.features.sets import design_matrix

    return design_matrix(df, base, "b5")


def fit_models(X: pd.DataFrame, y: np.ndarray, train: np.ndarray, seed: int, params: dict):
    from vaultic.views.anomaly import GlobalIsolationForest, RankNormalizer
    from vaultic.views.tabular import make_model

    b5 = make_model("xgboost", dict(params), seed=seed)
    b5.fit(X[train], y[train])
    iso = GlobalIsolationForest(n_estimators=200, seed=seed).fit(X[train].to_numpy(float), y[train])
    r_b5 = RankNormalizer().fit(b5.predict_proba(X[train])[:, 1])
    return b5, iso, r_b5


def parity(b5, X, splits, df, seed: int) -> dict:
    """Seed model vs the stored EXP-009 validation scores (step one, D263)."""
    from vaultic.sprint4.final import B5_RUN

    va = splits.validation.contains(df["day"])
    stored = pd.read_parquet(B5_RUN / "predictions.parquet")
    stored = stored[stored["split"] == "validation"].set_index("TransactionID")
    ids = df["TransactionID"].to_numpy()[va]
    want = stored.reindex(ids)[f"score_seed{seed}"].to_numpy()
    got = b5.predict_proba(X[va])[:, 1]
    diff = float(np.nanmax(np.abs(got - want)))
    return {"seed": seed, "rows": int(va.sum()), "missing": int(np.isnan(want).sum()),
            "max_abs_diff": diff, "passed": bool(diff <= PARITY_TOL and not np.isnan(want).any())}  # fmt: skip


# ---- detectors -----------------------------------------------------------------------------


def _windows(day: np.ndarray, days: list[int], width: int = 7):
    for d in days:
        yield d, (day > d - width) & (day <= d)


def feature_daily(X: pd.DataFrame, day: np.ndarray, ref: np.ndarray, days: list[int],
                  psi_alert: float) -> pd.DataFrame:  # fmt: skip
    """Per monitored day: feature PSI and KS (Holm) alerts, trailing 7 days vs reference."""
    from vaultic.drift.signals import feature_drift

    ref_X, rows = X[ref], []
    for d, cur in _windows(day, days):
        table = feature_drift(ref_X, X[cur], psi_alert=psi_alert)
        rows.append({"day": d, "max_psi": float(table["psi"].max()),
                     "feature_psi": bool(table["psi_alert"].any()),
                     "n_ks_alerts": int(table["ks_alert"].sum()),
                     "feature_ks": bool(table["ks_alert"].any())})  # fmt: skip
    return pd.DataFrame(rows)


def label_free_alarms(features: pd.DataFrame, score: np.ndarray, disagree: np.ndarray,
                      day: np.ndarray, ref: np.ndarray, days: list[int], psi_alert: float,
                      k: float = 3.0) -> dict:  # fmt: skip
    """Alarm days of the four label-free detectors (and their daily statistics); `features`
    is feature_daily's table for the same data."""
    from vaultic.drift.signals import DisagreementMonitor, psi

    ref_daily = pd.Series(disagree[ref]).groupby(day[ref]).mean().to_numpy()
    mon = DisagreementMonitor(k=k).fit(ref_daily)
    rows = []
    for d, cur in _windows(day, days):
        rows.append({"day": d, "score_psi_value": psi(score[ref], score[cur]),
                     "disagreement_z": mon.z(float(disagree[cur].mean()))})  # fmt: skip
    daily = features.merge(pd.DataFrame(rows), on="day")
    daily["score_psi"] = daily["score_psi_value"] > psi_alert
    daily["disagreement"] = daily["disagreement_z"] > mon.k
    return {"daily": daily, **{c: daily.loc[daily[c], "day"].tolist() for c in LABEL_FREE}}


def label_based_alarms(time, y, p, threshold: float, delay: int, deploy_day: int, last_day: int):
    from vaultic.drift.detectors import ADWIN, PageHinkley
    from vaultic.drift.label_delay import label_based_alarm_days, matured_error_stream

    day = np.asarray(time) // SECONDS_PER_DAY
    served = day >= deploy_day
    stream = matured_error_stream(np.asarray(time)[served], np.asarray(y)[served],
                                  np.asarray(p)[served], threshold, delay)  # fmt: skip
    return {
        "adwin": label_based_alarm_days(stream, ADWIN(delta=0.002), last_day),
        "page_hinkley": label_based_alarm_days(stream, PageHinkley(), last_day),
    }


def label_timing(alarm_days, start: int, deploy: int, delay: int, last: int) -> dict:
    """Descriptive (review S1, D265): with labels arriving at t + L, no label of a drifted row
    exists before start + L, and no label at all before deploy + L. Scoring stays as D260; these
    fields say which alarms could have been caused by the drift."""
    caused_from = start + delay
    return {
        "first_day_a_drift_label_arrives": caused_from,
        "first_day_any_label_arrives": deploy + delay,
        "drift_label_inside_window": bool(caused_from <= last),
        "alarms_on_or_after_drift_label": [a for a in alarm_days if caused_from <= a <= last],
    }


def score_alarms(alarm_days, start: int, first: int, last: int, injected: bool) -> dict:
    """Detection delay, false alarms per observed day, missed (D260 section 2.4)."""
    a = np.asarray(sorted(set(alarm_days)), dtype=float)
    a = a[(a >= first) & (a <= last)]
    if not injected:
        observed = last - first + 1
        return {"false_alarms": int(len(a)), "observed_days": observed,
                "false_alarms_per_day": len(a) / observed}  # fmt: skip
    before, after = a[a < start], a[a >= start]
    pre = start - first
    return {"delay_days": float(after[0] - start) if len(after) else None,
            "missed": not len(after), "false_alarms": int(len(before)), "observed_days": pre,
            "false_alarms_per_day": len(before) / pre if pre else None}  # fmt: skip


def h4(results: dict, delay: int = 30) -> dict:
    """D260 H4: feature PSI vs ADWIN at L = 30. Median delay over seeds (missed = infinite)
    shorter on >= 2 of 3 drifts, and PSI's false-alarm rate on the no-injection scenario not
    higher than ADWIN's (mean over seeds)."""

    def med(det, scen, key="delay_days"):
        v = [r[det if det in LABEL_FREE else f"{det}_L{delay}"][key] for r in results[scen]]
        v = [np.inf if x is None else x for x in v]
        return float(np.median(v))

    drifts = [s for s in SCENARIOS if s != "none"]
    per = {s: {"feature_psi_median_delay": med("feature_psi", s),
               "adwin_median_delay": med("adwin", s)} for s in drifts}  # fmt: skip
    wins = sum(p["feature_psi_median_delay"] < p["adwin_median_delay"] for p in per.values())
    fa = {d: float(np.mean([r[d if d in LABEL_FREE else f"{d}_L{delay}"]["false_alarms_per_day"]
                            for r in results["none"]])) for d in ("feature_psi", "adwin")}  # fmt: skip
    supported = wins >= 2 and fa["feature_psi"] <= fa["adwin"]
    return {
        "label_delay_days": delay,
        "per_drift": per,
        "psi_earlier_on": wins,
        "false_alarms_per_day_none": fa,
        "supported": bool(supported),
    }


def mvaf_disagreement(first: int, last: int, ref_days, k: float, final: bool) -> dict:
    """Descriptive (D260 section 2.2): the five-view MVAF disagreement on the unmodified data (no
    injection). Reference days 91-120 come from the cross-fitted views of fold crossfit_2 (views
    fitted on days 1-90; the only stored per-view scores of those days); monitored days 128-150
    from the fixed fold (views fitted on days 1-120) and, in the final run only, days 151-182 from
    EXP-200-final's stored bundle (read through the test-data guard, D144). The two model sets
    differ, so a shift at day 128 can come from the views, not the data: descriptive only."""
    from vaultic.drift.signals import DisagreementMonitor
    from vaultic.paths import INTERIM_DIR

    vt = pd.read_parquet(INTERIM_DIR / "view_table_d95.parquet",
                         columns=["day", "fold", "disagreement"])  # fmt: skip
    ref = vt[(vt["fold"] == "crossfit_2") & vt["day"].between(*ref_days)]
    mon = vt[(vt["fold"] == "fixed") & vt["day"].between(first, min(last, 150))]
    parts = [mon[["day", "disagreement"]]]
    if final and last > 150:
        from vaultic.eval.posthoc_guard import open_test_data

        path = open_test_data(BUNDLE, runs_dir=MAIN_RUNS)
        b = pd.read_parquet(path, columns=["day", "disagreement"])
        parts.append(b[b["day"].between(151, last)])
    cur = pd.concat(parts)
    m = DisagreementMonitor(k=k).fit(ref.groupby("day")["disagreement"].mean().to_numpy())
    day, val = cur["day"].to_numpy(), cur["disagreement"].to_numpy(float)
    rows = [{"day": d, "z": m.z(float(val[w].mean())) if w.any() else np.nan}
            for d, w in _windows(day, list(range(first, last + 1)))]  # fmt: skip
    alarms = [r["day"] for r in rows if r["z"] > k]
    return {"reference": "crossfit_2 views (fitted on days 1-90), days "
                         f"{ref_days[0]}-{ref_days[1]}", "daily_z": rows, "alarm_days": alarms,
            **score_alarms(alarms, 0, first, last, injected=False)}  # fmt: skip


# ---- the run -------------------------------------------------------------------------------


def run(cfg: dict, final: bool, log, out_dir: Path, run_dir: Path | None, head: str) -> dict:
    w = cfg["final_window"] if final else cfg["dev_window"]
    first, last, start = int(w["first_day"]), int(w["last_day"]), int(w["start_day"])
    deploy, ref_days = int(cfg["deploy_day"]), cfg["reference_days"]
    seeds, delays = cfg["seeds"], cfg["label_delay_days"]
    params = yaml.safe_load((CONFIG_DIR / f"{cfg['champion']}.yaml").read_text("utf-8"))["model"][
        "params"
    ]
    if final:
        check_mvaf_inputs()
    mvaf = mvaf_disagreement(first, last, ref_days, float(cfg["disagreement_k"]), final)
    df, uid, splits = load(last)  # dev: rows after day 150 are dropped before anything else
    base0 = base_features(df, uid, splits)
    y, time, day = df["isFraud"].to_numpy(), df["TransactionDT"].to_numpy(), df["day"].to_numpy()
    train = splits.train.contains(day)
    ref = (day >= ref_days[0]) & (day <= ref_days[1])
    thr_rows = (day >= cfg["threshold_days"][0]) & (day <= cfg["threshold_days"][1])
    days = list(range(first, last + 1))
    X0 = b5_matrix(df, base0)
    results = {s: [] for s in SCENARIOS}
    parity_rows, daily_out, feature_cache = [], [], {}
    for seed in seeds:
        t0 = clock.perf_counter()
        b5, iso, r_b5 = fit_models(X0, y, train, int(seed), params)
        par = parity(b5, X0, splits, df, int(seed))
        parity_rows.append(par)
        log(f"seed {seed}: models fitted ({clock.perf_counter() - t0:.0f} s); parity "
            f"max |diff| {par['max_abs_diff']:.2e} on {par['rows']} rows -> "
            f"{'passed' if par['passed'] else 'FAILED'}")  # fmt: skip
        if not par["passed"]:
            raise RuntimeError(f"parity failed for seed {seed}: {par}; stopping (D263)")
        from vaultic.eval.metrics import choose_f1_threshold

        threshold = float(choose_f1_threshold(y[thr_rows], b5.predict_proba(X0[thr_rows])[:, 1]))
        for scen in SCENARIOS:
            t1 = clock.perf_counter()
            dfi, bi, changed = inject(scen, df, base0, uid, splits, start, int(seed), cfg)
            X = b5_matrix(dfi, bi) if scen != "none" else X0
            p = b5.predict_proba(X)[:, 1]
            disagree = np.abs(r_b5.transform(p) - iso.transform(X.to_numpy(float))) / 2
            key = f"{scen}-{seed}" if scen == "velocity_mimicry" else scen  # seed-free data
            if key not in feature_cache:
                feature_cache[key] = feature_daily(X, day, ref, days, float(cfg["psi_alert"]))
            lf = label_free_alarms(feature_cache[key], p, disagree, day, ref, days,
                                   float(cfg["psi_alert"]), float(cfg["disagreement_k"]))  # fmt: skip
            row = {"seed": int(seed), "changed_rows": int(len(changed)), "threshold": threshold}
            for det in LABEL_FREE:
                row[det] = {**score_alarms(lf[det], start, first, last, scen != "none"),
                            "alarm_days": lf[det]}  # fmt: skip
            for L in delays:
                lb = label_based_alarms(time, y, p, threshold, int(L), deploy, last)
                for det in LABEL_BASED:
                    row[f"{det}_L{L}"] = {**score_alarms(lb[det], start, first, last,
                                                         scen != "none"), "alarm_days": lb[det],
                                          **label_timing(lb[det], start, deploy, int(L), last)}  # fmt: skip
            results[scen].append(row)
            daily_out.append(lf["daily"].assign(seed=int(seed), scenario=scen))
            log(f"  {scen}: {len(changed)} rows changed; psi "
                f"{row['feature_psi'].get('delay_days', '-')}, adwin L30 "
                f"{row['adwin_L30'].get('delay_days', '-')} ({clock.perf_counter() - t1:.0f} s)")  # fmt: skip
            del dfi, bi, X
        del b5, iso
    out = {"experiment": cfg["id"], "mode": "final" if final else "dev (days <= 150 only)",
           "data": "anonymized e-commerce transactions released by Vesta for the IEEE-CIS "
                   "competition", "git_commit": head,
           "window": {"first_day": first, "last_day": last, "start_day": start},
           "parity": parity_rows, "results": results, "h4": h4(results),
           "descriptive_mvaf_disagreement_none": mvaf,
           "summary": summarise(results, delays)}  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "e13_final" if final else "e13_dev"
    (out_dir / f"{name}.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    pd.concat(daily_out).to_csv(out_dir / f"{name}_daily.csv", index=False)
    (out_dir / f"{name}.md").write_text("\n".join(_markdown(out)) + "\n", "utf-8")
    if run_dir is not None:  # a copy in the run folder (review note)
        (run_dir / f"{name}.json").write_text(json.dumps(out, indent=1, default=float), "utf-8")
    log(f"{name} written to {out_dir}")
    return out


def summarise(results: dict, delays) -> list[dict]:
    dets = [*LABEL_FREE, *[f"{d}_L{L}" for d in LABEL_BASED for L in delays]]
    rows = []
    for scen, per_seed in results.items():
        for det in dets:
            r = [x[det] for x in per_seed]
            row = {"scenario": scen, "detector": det,
                   "false_alarms_per_day_mean": float(np.mean([x["false_alarms_per_day"] or 0
                                                               for x in r]))}  # fmt: skip
            if scen != "none":
                d = [np.inf if x["delay_days"] is None else x["delay_days"] for x in r]
                row.update(
                    median_delay_days=float(np.median(d)),
                    missed_seeds=int(sum(x["missed"] for x in r)),
                )
            rows.append(row)
    return rows


def _markdown(out: dict) -> list[str]:
    w = out["window"]
    md = [f"# E13 drift detection ({out['experiment']}, {out['mode']})", "",
          f"Data: {out['data']}. Monitored days {w['first_day']}-{w['last_day']}, injected drifts "
          f"start on day {w['start_day']}. Delay in days (inf = missed by the last day); false "
          "alarms per observed day (no extrapolation).", "",
          "Parity (seed models vs stored EXP-009 validation scores): "
          + ", ".join(f"seed {p['seed']} {p['max_abs_diff']:.1e}" for p in out["parity"]), "",
          "| scenario | detector | median delay (days) | missed seeds | false alarms per day |",
          "|---|---|---|---|---|"]  # fmt: skip
    for r in out["summary"]:
        md.append(
            f"| {r['scenario']} | {r['detector']} | {r.get('median_delay_days', '-')} | "
            f"{r.get('missed_seeds', '-')} | {r['false_alarms_per_day_mean']:.3f} |"
        )
    h = out["h4"]
    md += ["", f"## H4 (feature PSI vs ADWIN, L = {h['label_delay_days']})", "",
           f"PSI earlier on {h['psi_earlier_on']} of 3 drifts; false alarms per day on the "
           f"no-injection scenario: PSI {h['false_alarms_per_day_none']['feature_psi']:.3f}, ADWIN "
           f"{h['false_alarms_per_day_none']['adwin']:.3f}. **H4 supported: {h['supported']}** "
           "(descriptive evidence, no p-value; D260).", ""]  # fmt: skip
    md += [
        f"- {s}: PSI {v['feature_psi_median_delay']}, ADWIN {v['adwin_median_delay']}"
        for s, v in h["per_drift"].items()
    ]
    m = out["descriptive_mvaf_disagreement_none"]
    md += ["", "## Five-view MVAF disagreement, no injection (descriptive)", "",
           f"Reference: {m['reference']}. Alarm days: {m['alarm_days'] or 'none'}; false alarms "
           f"per observed day {m['false_alarms_per_day']:.3f}. The reference and monitored views "
           "are different model sets (D265)."]  # fmt: skip
    return md


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["dev"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((CONFIG_DIR / "EXP-113-final.yaml").read_text("utf-8"))
    if args.seeds is not None:
        cfg = {**cfg, "seeds": args.seeds}

    def log(msg):
        print(f"{clock.strftime('%H:%M:%S')} {msg}", flush=True)

    run(cfg, final=False, log=log, out_dir=DEV_OUT, run_dir=None, head="dev")


if __name__ == "__main__":
    main()
