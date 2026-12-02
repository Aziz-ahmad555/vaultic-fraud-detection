"""Freeze and guards for the Sprint 5 final runs (D260 section 0, D264).

  python -m vaultic.sprint5.final --freeze                  hash configs, data, libraries
  python -m vaultic.sprint5.final --exp EXP-106-tf-final    E6 on TabFormer (test period)
  python -m vaultic.sprint5.final --exp EXP-113-final       E13 on IEEE-CIS (days 128-182)

The guards are Sprint 4's (sprint4/final.py, built on fusion/final_run.py D108-D115) with
Sprint 5's own freeze record (research/frozen_sprint5.md): every setting of the frozen config
equals its pre-registered value (EXPECTED); the record matches every frozen file, every data
file and the library versions of .venv; a clean tree descending from the frozen commit (only the
logs, the freeze record and results under research/tables/sprint5/ may differ); not behind
origin; the order EXP-106-tf -> EXP-113 (one heavy job at a time); one final run per experiment
(a re-run needs --rerun-reason); an O_EXCL lock; FINAL-STARTED committed and pushed BEFORE any
test-period row is read.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import yaml

from vaultic.paths import CONFIG_DIR, DATA_DIR, REPO_ROOT, RESEARCH_DIR, RUNS_DIR
from vaultic.sprint4 import final as s4

FROZEN = RESEARCH_DIR / "frozen_sprint5.md"
FREEZE_RECORD = "research/frozen_sprint5.md"
LOG_FILES = {FREEZE_RECORD, "research/experiment_log.md", "research/decisions.md"}
OUTPUT_DIR = RESEARCH_DIR / "tables" / "sprint5"
OUTPUTS = ("research/tables/sprint5/",)
EXPERIMENTS = ("EXP-106-tf-final", "EXP-113-final")  # run order (D260, D264)
WHAT = {"EXP-106-tf-final": "E6 on TabFormer (synthetic, IBM) graph leakage A/B/C final run",
        "EXP-113-final": "E13 drift detectors x label delays x injected drifts final run"}  # fmt: skip
SEEDS = [0, 1, 2, 3, 4]
TUNED = ["EXP-106-tf-A-tuned", "EXP-106-tf-B-tuned", "EXP-106-tf-C-tuned", "EXP-106-tf-T5-tuned",
         "EXP-009"]  # fmt: skip

EXPECTED = {
    "EXP-106-tf-final": {
        ("status",): "frozen-final", ("venv",): ".venv", ("seeds",): SEEDS,
        ("bootstrap", "n"): 1000, ("bootstrap", "seed"): 0, ("label_delay_days",): 30,
        ("settings",): {"A": {"config": "EXP-106-tf-A-tuned", "kind": "graph-A"},
                        "B": {"config": "EXP-106-tf-B-tuned", "kind": "graph-B"},
                        "C": {"config": "EXP-106-tf-C-tuned", "kind": "graph-C"}},
        ("holm_family",): [["A", "C"], ["A", "B"], ["B", "C"]],
        ("primary_for_generalisation",): ["A", "B"],
        ("c_without_hub",): {"drop_features": ["g_shared_nonhub"]},
        ("delay_sweep",): {"B": [0, 7, 60], "C": [0, 7, 60]},
        ("entity_sets",): ["card", "card_merchant"],
        ("t5_reference",): "EXP-106-tf-T5-tuned", ("underpowered_below_test_frauds",): 100,
    },
    "EXP-113-final": {
        ("status",): "frozen-final", ("venv",): ".venv", ("seeds",): SEEDS,
        ("champion",): "EXP-009", ("deploy_day",): 121, ("reference_days",): [91, 120],
        ("threshold_days",): [147, 150],
        ("final_window",): {"first_day": 128, "last_day": 182, "start_day": 155},
        ("psi_alert",): 0.2, ("disagreement_k",): 3.0, ("trailing_window_days",): 7,
        ("label_delay_days",): [0, 7, 30, 60],
        ("drifts", "amount_shift"): {"product": "W", "factor": 3.0},
    },
}  # fmt: skip


def load_config(exp: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{exp}.yaml").read_text("utf-8"))


def check_settings(exp: str, cfg: dict) -> None:
    bad = []
    for path, want in EXPECTED[exp].items():
        got = cfg
        for k in path:
            got = got.get(k) if isinstance(got, dict) else None
        if got != want:
            bad.append(f"{'.'.join(map(str, path))} = {got!r} (pre-registered: {want!r})")
    if cfg.get("id") != exp:
        bad.append(f"id = {cfg.get('id')!r}")
    if bad:
        raise ValueError(f"{exp} settings differ from the pre-registration: " + "; ".join(bad))


def frozen_files() -> list[Path]:
    files = [CONFIG_DIR / f"{e}.yaml" for e in EXPERIMENTS]
    files += [CONFIG_DIR / f"{c}.yaml" for c in TUNED]
    files += [CONFIG_DIR / n for n in ("splits.yaml", "v_columns.yaml")]
    files += [RESEARCH_DIR / "preregistration_sprint5.md"]
    return files


def data_files() -> list[Path]:
    """Every data file a Sprint 5 final run reads (D112)."""
    from vaultic.data.uid import UID_PATH
    from vaultic.features.pipeline import features_path
    from vaultic.paths import MERGED_PATH

    tf_dir = DATA_DIR / "interim" / "tabformer"
    feats = DATA_DIR / "features" / "tabformer"
    return [tf_dir / "subsample.parquet", tf_dir / "subsample.json",
            *sorted(feats.glob("*.parquet")), MERGED_PATH, UID_PATH, features_path("uid"),
            s4.B5_RUN / "predictions.parquet", s4.B5_RUN / "metrics.json",
            # E13's descriptive MVAF disagreement (review S3)
            DATA_DIR / "interim" / "view_table_d95.parquet",
            DATA_DIR / "interim" / "demo_final_bundle.parquet",
            DATA_DIR / "interim" / "demo_final_bundle.parquet.TEST_DATA.json"]  # fmt: skip


def library_section() -> str:
    lines = ["", "## Library versions per environment (D114)", "", "| library | version |",
             "|---|---|"]  # fmt: skip
    lines += [f"| library `.venv:{k}` | `{v}` |" for k, v in s4.venv_versions(".venv").items()]
    return "\n".join(lines) + "\n"


def freeze() -> None:
    from vaultic.fusion.final_run import data_section, env_values
    from vaultic.reports.phase2_summary import write_freeze

    for e in EXPERIMENTS:
        check_settings(e, load_config(e))
    write_freeze(frozen_files(), FROZEN, title="Frozen configs for the Sprint 5 final runs "
                 "(EXP-106-tf, EXP-113; D260, D264)")  # fmt: skip
    with open(FROZEN, "a", encoding="utf-8") as f:
        f.write(data_section(data_files(), env_values()))
        f.write(library_section())
    commit = re.search(r"at git commit `([0-9a-f]{40})`", FROZEN.read_text("utf-8")).group(1)
    with open(RESEARCH_DIR / "decisions.md", "a", encoding="utf-8") as f:
        f.write(f"| FREEZE | {datetime.now().date().isoformat()} | Sprint 5 final-run configs "
                f"(EXP-106-tf-final, EXP-113-final), data files, data paths and library versions "
                f"of .venv frozen at git commit `{commit}` (research/frozen_sprint5.md) | — | "
                "Written by `vaultic.sprint5.final --freeze` | A Sprint 5 final run needs this "
                "row for its frozen commit (D113) | Default |\n")  # fmt: skip
    print(f"wrote {FROZEN}; logged the freeze of {commit[:12]}")


def require_order(exp: str, runs_dir: Path = RUNS_DIR) -> None:
    missing = [e for e in EXPERIMENTS[: EXPERIMENTS.index(exp)]
               if not s4.completed_final_runs(e, runs_dir)]  # fmt: skip
    if missing:
        raise RuntimeError(f"{exp} must wait: no completed final run of {missing}")


def start(exp: str, cfg: dict, rerun_reason: str | None) -> tuple[Path, str]:
    """All guards, then FINAL-STARTED committed and pushed. Nothing reads test data before."""
    from vaultic.eval.run import _guard_final_rerun, previous_final_runs
    from vaultic.fusion.final_run import (
        LOCK_NAME,
        check_data,
        check_git,
        check_origin,
        check_package_location,
        env_values,
        exclusive_lock,
        log_guard,
        record_start,
    )
    from vaultic.reports.phase2_summary import check_freeze

    check_settings(exp, cfg)
    require_order(exp)
    check_package_location()
    if exp == "EXP-113-final":  # metadata only, before FINAL-STARTED (review B1)
        from vaultic.sprint5.e13 import check_mvaf_inputs

        check_mvaf_inputs()
    if not FROZEN.exists() or check_freeze(FROZEN):
        raise RuntimeError(f"{FROZEN} is missing or a frozen file changed: "
                           f"{check_freeze(FROZEN) if FROZEN.exists() else 'no record'}")  # fmt: skip
    record = FROZEN.read_text("utf-8")
    s4.check_libraries_venv(record, cfg["venv"])
    head = check_git(FROZEN, REPO_ROOT, log_files=LOG_FILES, freeze_record=FREEZE_RECORD,
                     outputs=OUTPUTS)  # fmt: skip
    branch = check_origin(REPO_ROOT)
    with exclusive_lock(RUNS_DIR / exp / LOCK_NAME):
        prev = previous_final_runs(exp, RUNS_DIR)
        _guard_final_rerun(exp, RUNS_DIR, rerun_reason, RESEARCH_DIR / "decisions.md")
        logged = log_guard(exp, rerun_reason, branch, REPO_ROOT)
        if any(logged.values()) and not prev:
            with open(RESEARCH_DIR / "decisions.md", "a", encoding="utf-8") as f:
                f.write(f"| FINAL-RERUN | {datetime.now().date().isoformat()} | {exp} | --final "
                        f"re-run; earlier final run on record in the logs | — | {rerun_reason} | "
                        "Logged by sprint5.final |\n")  # fmt: skip
        hashes = check_data(record, data_files(), env_values())
        run_dir = RUNS_DIR / exp / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        record_start(run_dir, head, RESEARCH_DIR / "experiment_log.md",
                     extra_logs=[RESEARCH_DIR / "decisions.md"], repo=REPO_ROOT,
                     data_hashes=hashes, what=WHAT[exp], prereg="D260",
                     freeze_record=FREEZE_RECORD)  # fmt: skip
    return run_dir, head


def complete(run_dir: Path, cfg: dict, meta: dict) -> None:
    start_meta = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    (run_dir / "metrics.json").write_text(json.dumps(
        {**start_meta, "status": "completed",
         "completed": datetime.now().isoformat(timespec="seconds"), **meta},
        indent=1, default=str), "utf-8")  # fmt: skip
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")


def run_final(exp: str, cfg: dict, run_dir: Path, head: str) -> dict:
    log = s4_logger(run_dir)
    if exp == "EXP-106-tf-final":
        from vaultic.sprint5 import run as r5

        out = r5.evaluate_all(cfg, final=True, log=log, out_dir=OUTPUT_DIR, run_dir=run_dir,
                              head=head)  # fmt: skip
        return {"results": "research/tables/sprint5/e6_tf_final.json",
                "generalises": out["generalisation_rule_D260"]["generalises"]}  # fmt: skip
    from vaultic.sprint5 import e13

    out = e13.run(cfg, final=True, log=log, out_dir=OUTPUT_DIR, run_dir=run_dir, head=head)
    return {"results": "research/tables/sprint5/e13_final.json", "h4": out["h4"]["supported"]}


def s4_logger(run_dir: Path):
    from vaultic.sprint4.run import _logger

    return _logger(run_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--exp", choices=EXPERIMENTS)
    parser.add_argument("--rerun-reason", default=None)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    if not args.exp:
        parser.error("--freeze or --exp")
    cfg = load_config(args.exp)
    run_dir, head = start(args.exp, cfg, args.rerun_reason)
    meta = run_final(args.exp, cfg, run_dir, head)
    complete(run_dir, cfg, meta)
    print(f"{args.exp} completed; results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
