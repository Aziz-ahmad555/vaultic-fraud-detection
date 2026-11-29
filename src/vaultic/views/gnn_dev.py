"""GraphSAGE development tooling (E7), VALIDATION ONLY. Needs .venv-torch.

  python -m vaultic.views.gnn_dev probe [--batches 60]

Loads the merged data, keeps rows up to the validation period's last day (the test period is
dropped before anything is built), builds the tabular-view features (D89), the temporal graph
(D253) and the training-row preprocessing (D254), then times training batches and one full
validation pass. Writes research/tables/gnn/probe.json: seconds per batch, the extrapolated
seconds per epoch (vs the 30-minute fallback of D249), validation pass seconds, peak memory.
"""

from __future__ import annotations

import argparse
import json
import time as clock

import numpy as np
import pandas as pd

from vaultic.data.load import SECONDS_PER_DAY

FALLBACK_EPOCH_SECONDS = 30 * 60  # D249: E7 is reported as not run above this


def load_dev_inputs(splits):
    """(df, uid, X, y) for days <= the validation period's last day; X = tabular view."""
    from vaultic.data.load import load_merged
    from vaultic.data.uid import UID_PATH
    from vaultic.features.pipeline import features_path
    from vaultic.features.sets import design_matrix
    from vaultic.paths import MERGED_PATH

    df = load_merged(MERGED_PATH)
    keep = (df["TransactionDT"].to_numpy() // SECONDS_PER_DAY) <= splits.validation.last
    df = df[keep].reset_index(drop=True)
    base = pd.read_parquet(features_path(splits.uid_variant))[keep].reset_index(drop=True)
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", splits.uid_variant])[keep]
    for other in (base, uids):
        if not (other["TransactionID"].to_numpy() == df["TransactionID"].to_numpy()).all():
            raise ValueError("feature or uid file not aligned with the merged data")
    X = design_matrix(df, base, "tabular_view").to_numpy(dtype=np.float32)
    uid = uids[splits.uid_variant].reset_index(drop=True).astype(str)
    y = df["isFraud"].to_numpy(dtype=np.float32)
    assert (df["TransactionDT"] // SECONDS_PER_DAY).max() <= splits.validation.last
    return df, uid, X, y


def probe(batches: int) -> dict:
    import psutil

    from vaultic.data.splits import load_splits
    from vaultic.paths import REPO_ROOT
    from vaultic.views.gnn import GnnParams, TxPreprocessor, predict, train_gnn
    from vaultic.views.graph_sampler import TemporalGraph

    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    note = lambda: peak.append(proc.memory_info().rss)  # noqa: E731
    t0 = clock.perf_counter()
    splits = load_splits()
    df, uid, X_raw, y = load_dev_inputs(splits)
    note()
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    train_rows = np.flatnonzero(splits.train.contains(day))
    val_rows = np.flatnonzero(splits.validation.contains(day))
    graph_cols = [c for c in df.columns if c in
                  ("TransactionID", "TransactionDT", "card1", "card2", "card3", "card4", "card5",
                   "card6", "addr1", "addr2", "P_emaildomain", "R_emaildomain", "DeviceInfo",
                   "DeviceType")]  # fmt: skip
    g = TemporalGraph.from_frame(df[graph_cols], uid)
    del df
    note()
    prep = TxPreprocessor().fit(X_raw[train_rows])
    X = prep.transform(X_raw)
    del X_raw
    note()
    load_s = clock.perf_counter() - t0
    params = GnnParams(max_epochs=1, patience=1)
    started = clock.perf_counter()
    model, info = train_gnn(g, X, y, train_rows, val_rows[:2048], params, seed=0,
                            max_batches=batches, log=lambda m: None)  # fmt: skip
    note()
    per_batch = info["epochs"][0]["train_seconds"] / info["epochs"][0]["batches"]
    started = clock.perf_counter()
    predict(model, g, X, val_rows, params)
    val_s = clock.perf_counter() - started
    note()
    n_batches = int(np.ceil(len(train_rows) / params.batch_size))
    out = {
        "note": "development timing, validation only; test period dropped before loading",
        "train_rows": int(len(train_rows)),
        "validation_rows": int(len(val_rows)),
        "features": int(X.shape[1]),
        "graph_nodes": int(len(g.nodes)),
        "batch_size": params.batch_size,
        "hidden": params.hidden,
        "fanout": list(params.fanout),
        "load_seconds": round(load_s, 1),
        "timed_batches": int(info["epochs"][0]["batches"]),
        "seconds_per_batch": round(per_batch, 3),
        "batches_per_epoch": n_batches,
        "epoch_seconds_estimate": round(per_batch * n_batches, 0),
        "validation_pass_seconds": round(val_s, 1),
        "fallback_epoch_seconds": FALLBACK_EPOCH_SECONDS,
        "within_fallback": per_batch * n_batches <= FALLBACK_EPOCH_SECONDS,
        "peak_rss_gb": round(max(peak) / 2**30, 2),
    }
    path = REPO_ROOT / "research" / "tables" / "gnn"
    path.mkdir(parents=True, exist_ok=True)
    (path / "probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def suggest_gnn_params(trial):
    """D254 search space; batch size, fanout, epochs and patience fixed."""
    from vaultic.views.gnn import GnnParams

    return GnnParams(
        hidden=trial.suggest_categorical("hidden", [32, 64, 128]),
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
    )


def tune(trials: int, name: str = "E7-gnn") -> dict:
    """D254: `trials` Optuna (TPE, seed 0) trials, each a full training with early stopping on
    validation PR-AUC (days 128-150), seed 0; resumable (SQLite study). Writes
    experiments/tuning/<name>/study.db and research/tuning_<name>.md / .json."""
    import optuna

    from vaultic.data.splits import load_splits
    from vaultic.paths import REPO_ROOT, RESEARCH_DIR
    from vaultic.views.gnn import TxPreprocessor, train_gnn
    from vaultic.views.graph_sampler import TemporalGraph

    splits = load_splits()
    df, uid, X_raw, y = load_dev_inputs(splits)
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    train_rows = np.flatnonzero(splits.train.contains(day))
    val_rows = np.flatnonzero(splits.validation.contains(day))
    g = TemporalGraph.from_frame(df.drop(columns="isFraud"), uid)
    del df
    X = TxPreprocessor().fit(X_raw[train_rows]).transform(X_raw)
    del X_raw

    # eval/tune.TUNING_DIR, not imported: eval.tune pulls in xgboost, which must not load
    # next to torch on Windows (D40)
    out_dir = REPO_ROOT / "experiments" / "tuning" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{(out_dir / 'study.db').as_posix()}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        load_if_exists=True,
    )

    def objective(trial):
        params = suggest_gnn_params(trial)
        started = clock.perf_counter()
        _, info = train_gnn(g, X, y, train_rows, val_rows, params, seed=0,
                            log=lambda m: print(f"trial {trial.number} {m}", flush=True))  # fmt: skip
        trial.set_user_attr("epochs", len(info["epochs"]))
        trial.set_user_attr("best_epoch", int(np.argmax([e["val_pr_auc"]
                                                         for e in info["epochs"]])))  # fmt: skip
        trial.set_user_attr("seconds", clock.perf_counter() - started)
        return info["best_val_pr_auc"]

    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    if trials - len(done) > 0:
        study.optimize(objective, n_trials=trials - len(done))
    best = study.best_trial
    result = {
        "name": name,
        "trials": len([t for t in study.trials if t.state.name == "COMPLETE"]),
        "best_val_pr_auc": best.value,
        "params": best.params,
        "best_epoch": best.user_attrs.get("best_epoch"),
        "minutes": sum(t.user_attrs.get("seconds", 0) for t in study.trials) / 60,
        "scope": "validation days 128-150, seed 0; test period dropped before loading",
    }
    (RESEARCH_DIR / f"tuning_{name}.json").write_text(json.dumps(result, indent=1), "utf-8")
    rows = sorted(study.trials, key=lambda t: -(t.value or -1))
    lines = [f"# Tuning {name} (D254)", "", f"{result['scope']}. Best: {best.value:.4f} "
             f"(trial {best.number}).", "", "| trial | val PR-AUC | params | epochs | minutes |",
             "|---|---|---|---|---|"]  # fmt: skip
    for t in rows:
        lines.append(f"| {t.number} | {t.value if t.value is None else round(t.value, 4)} | "
                     f"{t.params} | {t.user_attrs.get('epochs')} | "
                     f"{t.user_attrs.get('seconds', 0) / 60:.1f} |")  # fmt: skip
    (RESEARCH_DIR / f"tuning_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--batches", type=int, default=60)
    t = sub.add_parser("tune")
    t.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    if args.cmd == "probe":
        print(json.dumps(probe(args.batches), indent=1))
    else:
        print(json.dumps(tune(args.trials), indent=1))


if __name__ == "__main__":
    main()
