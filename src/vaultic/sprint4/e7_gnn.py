"""E7 final, GraphSAGE part (D249 section 2, D254 (7), D258). Runs in .venv-torch only, as a
subprocess of `python -m vaultic.sprint4.final --exp EXP-107-final` (torch and xgboost never share
a process, D40):

  python -m vaultic.sprint4.e7_gnn <run folder> [--dev]

--dev is the dry run of sprint4/run.py (DEV): rows after day 150 dropped after loading,
validation 128-143, "test" 144-150, seed 0 only, one epoch; no guard (nothing of the test period
is loaded).

Refuses unless the folder is a started EXP-107-final run whose FINAL-STARTED row is logged and
the .venv-torch library versions equal the freeze record. Builds the temporal graph over every
row (sampling is strictly before t, D253), fits the preprocessor on training rows, trains seeds
0-4 with the tuned settings (trial 6, D255) and validation early stopping, then scores validation
and test rows once. Writes gnn_predictions.parquet and gnn_info.json into the run folder.
"""

from __future__ import annotations

import json
import sys
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from vaultic.data.load import SECONDS_PER_DAY


def main(run_dir: Path, dev: bool = False) -> None:
    from vaultic.data.load import load_merged
    from vaultic.data.splits import load_splits
    from vaultic.data.uid import UID_PATH
    from vaultic.features.pipeline import features_path
    from vaultic.features.sets import design_matrix
    from vaultic.paths import MERGED_PATH
    from vaultic.sprint4.final import (
        FROZEN,
        check_libraries_venv,
        load_config,
        require_started,
    )
    from vaultic.views.gnn import GnnParams, TxPreprocessor, predict, train_gnn
    from vaultic.views.graph_sampler import TemporalGraph

    if not dev:
        require_started(run_dir, "EXP-107-final")
        check_libraries_venv(FROZEN.read_text("utf-8"), ".venv-torch")
    if "xgboost" in sys.modules:
        raise RuntimeError("xgboost is loaded next to torch (D40)")
    cfg = load_config("EXP-107-final")
    p = dict(cfg["gnn"])
    if dev:
        cfg["seeds"], p["max_epochs"] = [0], 1
    params = GnnParams(**{**p, "fanout": tuple(p["fanout"])})

    splits = load_splits()
    df = load_merged(MERGED_PATH)
    base = pd.read_parquet(features_path(splits.uid_variant))
    uids = pd.read_parquet(UID_PATH, columns=["TransactionID", splits.uid_variant])
    for other in (base, uids):
        if not np.array_equal(other["TransactionID"].to_numpy(), df["TransactionID"].to_numpy()):
            raise ValueError("feature or uid file not aligned with the merged data")
    if dev:
        from vaultic.sprint4.run import dev_splits

        splits, keep = dev_splits(splits, df["TransactionDT"].to_numpy())
        df, base, uids = (x[keep].reset_index(drop=True) for x in (df, base, uids))
    X_raw = design_matrix(df, base, "tabular_view").to_numpy(dtype=np.float32)
    del base
    day = df["TransactionDT"].to_numpy() // SECONDS_PER_DAY
    tr = np.flatnonzero(splits.train.contains(day))
    va = np.flatnonzero(splits.validation.contains(day))
    te = np.flatnonzero(splits.test.contains(day))
    y = df["isFraud"].to_numpy(dtype=np.float32)
    g = TemporalGraph.from_frame(df.drop(columns="isFraud"), uids[splits.uid_variant].astype(str))
    X = TxPreprocessor().fit(X_raw[tr]).transform(X_raw)
    del X_raw
    rows = np.concatenate([va, te])
    out = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()[rows],
                        "split": np.where(np.isin(rows, te), "test", "validation"),
                        "label": y[rows]})  # fmt: skip
    del df
    info = {"params": p, "train_rows": int(len(tr)), "validation_rows": int(len(va)),
            "test_rows": int(len(te)), "features": int(X.shape[1]), "seeds": {}}  # fmt: skip
    for seed in cfg["seeds"]:
        started = clock.perf_counter()
        model, hist = train_gnn(g, X, y, tr, va, params, seed=seed,
                                log=lambda m, s=seed: print(f"seed {s} {m}", flush=True))  # fmt: skip
        out[f"score_seed{seed}"] = predict(model, g, X, rows, params)
        info["seeds"][seed] = {"best_val_pr_auc": hist["best_val_pr_auc"],
                               "epochs": len(hist["epochs"]),
                               "best_epoch": int(np.argmax([e["val_pr_auc"]
                                                            for e in hist["epochs"]])),
                               "minutes": round((clock.perf_counter() - started) / 60, 1)}  # fmt: skip
        print(f"seed {seed} done: {info['seeds'][seed]}", flush=True)
    out.to_parquet(run_dir / "gnn_predictions.parquet", index=False)
    (run_dir / "gnn_info.json").write_text(json.dumps(info, indent=1), "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), dev="--dev" in sys.argv[2:])
