"""Freeze and guards for the Sprint 4 final runs (D249 section 0, D258).

  python -m vaultic.sprint4.final --freeze                  hash configs, data, libraries
  python -m vaultic.sprint4.final --exp EXP-106-final       ONE final run (test period)

The guards are the stage-2 ones (stage2/final.py, built on fusion/final_run.py D108-D115) with
Sprint 4's own freeze record (research/frozen_sprint4.md): every setting of the frozen config
equals its pre-registered value (EXPECTED); the freeze record matches every frozen file, every
data file (the merged data, uids, every feature parquet incl. the 14 E6 graph files, the stored
B5 run) and the library versions of both environments (.venv; .venv-torch for E7's GraphSAGE);
a clean tree descending from the frozen commit (only the logs, the freeze record and results
added under research/tables/sprint4/ may differ); not behind origin; the run order
E6 -> E7 -> EXP-130 (D249, one heavy job at a time); one final run per experiment (a re-run
needs --rerun-reason); an O_EXCL lock; and the FINAL-STARTED row committed and pushed BEFORE any
test data is read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

from vaultic.paths import CONFIG_DIR, REPO_ROOT, RESEARCH_DIR, RUNS_DIR

FROZEN = RESEARCH_DIR / "frozen_sprint4.md"
FREEZE_RECORD = "research/frozen_sprint4.md"
LOG_FILES = {FREEZE_RECORD, "research/experiment_log.md", "research/decisions.md"}
OUTPUT_DIR = RESEARCH_DIR / "tables" / "sprint4"
OUTPUTS = ("research/tables/sprint4/",)
EXPERIMENTS = ("EXP-106-final", "EXP-107-final", "EXP-130-final")  # run order (D249, D258)
MAIN_CHECKOUT = REPO_ROOT.parent.parent if REPO_ROOT.parent.name == ".worktrees" else REPO_ROOT
VENVS = {".venv": MAIN_CHECKOUT / ".venv", ".venv-torch": REPO_ROOT / ".venv-torch"}
# the stored Phase 2 B5 final run (Table 1), read for E6's reference and HR2's comparison
B5_RUN = MAIN_CHECKOUT / "experiments" / "runs" / "EXP-009" / "20261008-211052-888539"
SPRINT4_EXTRA_LIBRARIES = ("torch_geometric", "psutil")  # on top of fusion/final_run.LIBRARIES
WHAT = {"EXP-106-final": "E6 graph leakage settings A/B/C final run",
        "EXP-107-final": "E7 GraphSAGE vs graph features + XGBoost final run",
        "EXP-130-final": "EXP-130 fraud rings final run"}  # fmt: skip
SEEDS = [0, 1, 2, 3, 4]
GNN_PARAMS = {
    "hidden": 128,
    "lr": 0.0010165558775187275,
    "weight_decay": 1.1981845126013873e-05,
    "dropout": 0.1748127815197366,
    "batch_size": 1024,
    "max_epochs": 6,
    "patience": 2,
    "fanout": [10, 5],
}  # fmt: skip  (D255: trial 6; D254 fixed settings)
# the setting-C graph columns that read labels (review S2, D258): dropped in E7's descriptive arm
GRAPH_LABEL_COLUMNS = ["g_fraud_rate_card", "g_fraud_rate_email", "g_fraud_rate_address",
                       "g_fraud_rate_device", "g_twohop_fraud", "g_comp_fraud_rate",
                       "g_comm_fraud_rate"]  # fmt: skip
FLAG_THRESHOLDS = {
    "primary": 0.973574216041679,
    "device": 0.486620839644258,
    "card_device": 0.9691039814982068,
}  # fmt: skip  (EXP-130-dev, D252)

# D249 / D250 / D254-D258 values of every setting the final runs read from their configs
EXPECTED = {
    "EXP-106-final": {
        ("status",): "frozen-final", ("venv",): ".venv", ("seeds",): SEEDS,
        ("bootstrap", "n"): 1000, ("bootstrap", "seed"): 0, ("label_delay_days",): 30,
        ("settings",): {"A": {"config": "EXP-106-A-tuned", "features": "b5_graph_A"},
                        "B": {"config": "EXP-106-B-tuned", "features": "b5_graph_B"},
                        "C": {"config": "EXP-106-C-tuned", "features": "b5_graph_C"}},
        ("holm_family",): [["A", "C"], ["A", "B"], ["B", "C"]], ("primary",): ["A", "C"],
        ("c_without_hub",): {"drop_features": ["g_shared_nonhub"]},
        ("delay_sweep",): {"B": [0, 7, 60], "C": [0, 7, 60]},
        ("entity_sets",): ["device", "card_device"],
        ("b5_reference",): "EXP-009",
    },
    "EXP-107-final": {
        ("status",): "frozen-final", ("venv",): ".venv", ("gnn_venv",): ".venv-torch",
        ("seeds",): SEEDS, ("bootstrap", "n"): 1000, ("bootstrap", "seed"): 0,
        ("gnn",): GNN_PARAMS, ("comparator",): {"config": "EXP-107-xgb-tuned",
                                               "features": "tabular_graph"},
        ("holm_family",): ["all_test_rows", "graph_available_rows"],
        ("primary",): "all_test_rows", ("availability",): "g_shared_nonhub > 0",
        ("descriptive_no_label_comparator",): {"drop_features": GRAPH_LABEL_COLUMNS},
    },
    "EXP-130-final": {
        ("status",): "frozen-final", ("venv",): ".venv", ("seeds",): SEEDS,
        ("bootstrap", "n"): 1000, ("bootstrap", "seed"): 0, ("label_delay_days",): 30,
        ("window_days",): 30, ("min_flagged",): 50, ("flag_thresholds",): FLAG_THRESHOLDS,
        ("variants",): ["primary", "device", "card_device"], ("primary_variant",): "primary",
        ("hr2_features",): ["r_flagged", "r_score", "r_uids"], ("hr2_config",): "EXP-009",
        ("holm_family",): ["HR1", "HR2"], ("hr1_p",): "one-sided",
        ("descriptive_lift_delay_days",): 0,
        ("labelling_rule_count",): {"keys": ["email_pair", "address"], "label_delay_days": 30},
    },
}  # fmt: skip


def load_config(exp: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{exp}.yaml").read_text("utf-8"))


def check_settings(exp: str, cfg: dict) -> None:
    """Every setting equals its pre-registered value (as stage2.final.check_settings)."""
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


def tuned_configs() -> list[str]:
    return ["EXP-106-A-tuned", "EXP-106-B-tuned", "EXP-106-C-tuned", "EXP-107-xgb-tuned",
            "EXP-009"]  # fmt: skip


def frozen_files() -> list[Path]:
    """Configs and parameter files the Sprint 4 final runs depend on (code is frozen by the
    commit: check_git refuses any changed file)."""
    files = [CONFIG_DIR / f"{e}.yaml" for e in EXPERIMENTS]
    files += [CONFIG_DIR / f"{c}.yaml" for c in tuned_configs()]
    files += [CONFIG_DIR / n for n in ("splits.yaml", "v_columns.yaml")]
    files += [RESEARCH_DIR / "preregistration_sprint4.md",
              RESEARCH_DIR / "tables" / "rings" / "rings_dev.json",
              RESEARCH_DIR / "tuning_E7-gnn.json"]  # fmt: skip
    return files


def data_files() -> list[Path]:
    """Every data file a Sprint 4 final run reads (D112)."""
    from vaultic.data.uid import UID_PATH
    from vaultic.paths import FEATURES_DIR, MERGED_PATH

    return [MERGED_PATH, UID_PATH, *sorted(FEATURES_DIR.glob("*.parquet")),
            B5_RUN / "predictions.parquet", B5_RUN / "metrics.json"]  # fmt: skip


def library_versions() -> dict[str, str]:
    """fusion/final_run.LIBRARIES (torch and optuna included) plus torch_geometric and psutil."""
    import importlib.metadata as md

    from vaultic.fusion.final_run import library_versions as base

    out = base()
    for name in SPRINT4_EXTRA_LIBRARIES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "not installed"
    return out


def venv_versions(venv: str) -> dict[str, str]:
    py = VENVS[venv] / "Scripts" / "python.exe"
    code = ("import json; from vaultic.sprint4.final import library_versions; "
            "print(json.dumps(library_versions()))")  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    out = subprocess.run([str(py), "-c", code], capture_output=True, text=True, env=env,
                         check=True)  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])


def library_section_venvs() -> str:
    lines = ["", "## Library versions per environment (D114)", "", "| library | version |",
             "|---|---|"]  # fmt: skip
    for venv in sorted(VENVS):
        lines += [f"| library `{venv}:{k}` | `{v}` |" for k, v in venv_versions(venv).items()]
    return "\n".join(lines) + "\n"


def check_libraries_venv(record: str, venv: str) -> dict[str, str]:
    from vaultic.fusion.final_run import LIB_ROW

    frozen = {k.split(":", 1)[1]: v for k, v in LIB_ROW.findall(record)
              if k.startswith(f"{venv}:")}  # fmt: skip
    if not frozen:
        raise RuntimeError(f"the freeze record has no library versions for {venv}")
    now = library_versions()
    diff = {k: (frozen.get(k), now.get(k)) for k in set(frozen) | set(now)
            if frozen.get(k) != now.get(k)}  # fmt: skip
    if diff:
        raise RuntimeError(f"library versions differ from the freeze (frozen, now): {diff}; "
                           f"is this the {venv} interpreter?")  # fmt: skip
    return now


def freeze() -> None:
    from vaultic.fusion.final_run import data_section, env_values
    from vaultic.reports.phase2_summary import write_freeze

    for e in EXPERIMENTS:
        check_settings(e, load_config(e))
    write_freeze(frozen_files(), FROZEN, title="Frozen configs for the Sprint 4 final runs "
                 "(E6, E7, EXP-130; D249, D258)")  # fmt: skip
    with open(FROZEN, "a", encoding="utf-8") as f:
        f.write(data_section(data_files(), env_values()))
        f.write(library_section_venvs())
    commit = re.search(r"at git commit `([0-9a-f]{40})`", FROZEN.read_text("utf-8")).group(1)
    with open(RESEARCH_DIR / "decisions.md", "a", encoding="utf-8") as f:
        f.write(f"| FREEZE | {datetime.now().date().isoformat()} | Sprint 4 final-run configs "
                f"(EXP-106/107/130-final), data files, data paths and library versions of .venv "
                f"and .venv-torch frozen at git commit `{commit}` (research/frozen_sprint4.md) | "
                "— | Written by `vaultic.sprint4.final --freeze` | A Sprint 4 final run needs "
                "this row for its frozen commit (D113) | Default |\n")  # fmt: skip
    print(f"wrote {FROZEN}; logged the freeze of {commit[:12]}")


def completed_final_runs(exp: str, runs_dir: Path = RUNS_DIR) -> list[Path]:
    root = runs_dir / exp
    if not root.exists():
        return []
    done = []
    for d in sorted(root.iterdir()):
        m = d / "metrics.json"
        if m.exists():
            meta = json.loads(m.read_text("utf-8"))
            if meta.get("mode") == "final" and meta.get("status") == "completed":
                done.append(d)
    return done


def require_order(exp: str, runs_dir: Path = RUNS_DIR) -> None:
    """E6 -> E7 -> EXP-130: an experiment is refused until every earlier one has a completed
    final run."""
    missing = [e for e in EXPERIMENTS[: EXPERIMENTS.index(exp)]
               if not completed_final_runs(e, runs_dir)]  # fmt: skip
    if missing:
        raise RuntimeError(f"{exp} must wait: no completed final run of {missing} (order "
                           f"{' -> '.join(EXPERIMENTS)})")  # fmt: skip


def require_started(run_dir: Path, exp: str, log: Path = RESEARCH_DIR / "experiment_log.md"):
    """For a step running in another process (E7's GraphSAGE in .venv-torch): the run folder
    must be a started final run of `exp` whose FINAL-STARTED row is in the experiment log."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "metrics.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    if run_dir.parent.name != exp or meta.get("mode") != "final" or meta.get("status") != "started":
        raise RuntimeError(f"{run_dir} is not a started final run of {exp}")
    rows = [
        line
        for line in log.read_text("utf-8").splitlines()
        if line.startswith(f"| {exp} |") and "FINAL-STARTED" in line and run_dir.name in line
    ]
    if not rows:
        raise RuntimeError(f"no FINAL-STARTED row for {exp} run {run_dir.name} in {log.name}")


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
    if not FROZEN.exists() or check_freeze(FROZEN):
        raise RuntimeError(f"{FROZEN} is missing or a frozen file changed: "
                           f"{check_freeze(FROZEN) if FROZEN.exists() else 'no record'}")  # fmt: skip
    record = FROZEN.read_text("utf-8")
    check_libraries_venv(record, cfg["venv"])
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
                        "Logged by sprint4.final |\n")  # fmt: skip
        hashes = check_data(record, data_files(), env_values())
        run_dir = RUNS_DIR / exp / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        record_start(run_dir, head, RESEARCH_DIR / "experiment_log.md",
                     extra_logs=[RESEARCH_DIR / "decisions.md"], repo=REPO_ROOT,
                     data_hashes=hashes, what=WHAT[exp], prereg="D249",
                     freeze_record=FREEZE_RECORD)  # fmt: skip
    return run_dir, head


def complete(run_dir: Path, cfg: dict, meta: dict) -> None:
    start_meta = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    (run_dir / "metrics.json").write_text(json.dumps(
        {**start_meta, "status": "completed",
         "completed": datetime.now().isoformat(timespec="seconds"), **meta},
        indent=1, default=str), "utf-8")  # fmt: skip
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")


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
    from vaultic.sprint4 import run as sprint4_run

    cfg = load_config(args.exp)
    run_dir, head = start(args.exp, cfg, args.rerun_reason)
    meta = sprint4_run.FINAL[args.exp](cfg, run_dir, head)
    complete(run_dir, cfg, meta)
    print(f"{args.exp} completed; results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
