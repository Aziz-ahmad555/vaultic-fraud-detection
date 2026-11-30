"""Sprint 4 final-run plumbing (sprint4/final.py, sprint4/run.py; D249, D250, D258): frozen-final
configs equal the pre-registered settings, the E6 arm list, HR1's lift bootstrap, the D250 (3)
labelling-rule count, and the start check of the GraphSAGE subprocess. Hand examples only."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.features import sets
from vaultic.paths import REPO_ROOT
from vaultic.sprint4.final import EXPERIMENTS, check_settings, load_config, require_started
from vaultic.sprint4.run import (
    e6_arms,
    email_pair_key,
    lift_bootstrap,
    linked_to_known_fraud,
    weighted_lift,
)

D = SECONDS_PER_DAY


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_frozen_final_configs_match_the_preregistration(exp):
    cfg = load_config(exp)
    check_settings(exp, cfg)
    bad = {**cfg, "seeds": [0, 1, 2]}
    with pytest.raises(ValueError, match="seeds"):
        check_settings(exp, bad)


def test_frozen_final_configs_are_refused_by_the_harness():
    from vaultic.eval.run import load_config as harness_load
    from vaultic.paths import CONFIG_DIR

    for exp in EXPERIMENTS:
        with pytest.raises(ValueError, match="frozen final"):
            harness_load(CONFIG_DIR / f"{exp}.yaml")


def test_e6_arms_reuse_each_settings_tuned_hyperparameters():
    cfg = load_config("EXP-106-final")
    arms = {a["name"]: a for a in e6_arms(cfg)}
    assert len(arms) == 16
    for a in arms.values():
        assert a["features"] in sets.EXTRA_FEATURES
        setting = a["name"][0]
        assert a["config"] == f"EXP-106-{setting}-tuned"  # D256: no re-tuning
    assert arms["C_nohub"]["drop"] == ["g_shared_nonhub"]
    assert arms["C"]["features"] == "b5_graph_C" and sets.EXTRA_FEATURES["b5_graph_C"] == ("graph",)
    assert arms["B_L60"]["features"] == "b5_graph_B_L60"
    assert sets.EXTRA_FEATURES["b5_graph_A_card_device"] == ("graph-A-card_device",)


def test_weighted_lift_by_hand():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0], float)
    flagged = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], float)
    assert weighted_lift(y, flagged, np.ones(10)) == pytest.approx((1 / 2) / (2 / 10))
    w = np.array([2, 0, 1, 1, 1, 1, 1, 1, 1, 1], float)  # row 1 dropped, row 0 twice
    assert weighted_lift(y, flagged, w) == pytest.approx(1.0 / (3 / 10))
    assert np.isnan(weighted_lift(y, np.zeros(10), np.ones(10)))


def test_lift_bootstrap_point_ci_and_one_sided_p():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(float)
    flagged = np.zeros(2000)
    flagged[np.flatnonzero(y)[:40]] = 1  # flagged rows are all frauds: a strong signal
    flagged[np.flatnonzero(y == 0)[:40]] = 1
    r = lift_bootstrap(y, flagged, n_boot=200, seed=0)
    assert r["lift"] == pytest.approx(0.5 / y.mean())
    assert r["ci_low"] < r["lift"] < r["ci_high"] and r["p_one_sided"] == 0.0
    flat = lift_bootstrap(y, np.ones(2000), n_boot=50, seed=0)  # everything flagged: lift 1
    assert flat["lift"] == pytest.approx(1.0) and flat["p_one_sided"] == 1.0
    groups = np.repeat(np.arange(200), 10)
    cl = lift_bootstrap(y, flagged, groups, n_boot=200, seed=0)
    assert cl["lift"] == r["lift"]  # same point estimate; only the resampling unit differs


def test_linked_to_known_fraud_by_hand():
    """Key a: fraud at day 1 (known from day 31 with L = 30); key b: fraud at day 10 only."""
    key = np.array(["a", "a", "a", "b", "b", None, "a"], dtype=object)
    time = np.array([1, 20, 31, 10, 45, 50, 31], dtype=np.int64) * D
    time[6] -= 1  # one second before the label of day 1 is known
    y = np.array([1, 0, 0, 1, 0, 1, 0])
    out = linked_to_known_fraud(key, time, y, delay_days=30)
    assert out.tolist() == [False, False, True, False, True, False, False]
    with pytest.raises(ValueError):
        linked_to_known_fraud(key, time, y, delay_days=0)


def test_email_pair_key_missing_only_when_both_missing():
    df = pd.DataFrame(
        {"P_emaildomain": ["x.com", None, None], "R_emaildomain": [None, "y.com", None]}
    )
    assert email_pair_key(df).tolist() == ["x.com|", "|y.com", None]


def test_gnn_step_refuses_a_folder_that_is_not_a_started_final_run(tmp_path):
    run = tmp_path / "EXP-107-final" / "20990101-000000-000000"
    run.mkdir(parents=True)
    log = tmp_path / "experiment_log.md"
    log.write_text("", "utf-8")
    with pytest.raises(RuntimeError, match="not a started final run"):
        require_started(run, "EXP-107-final", log)
    (run / "metrics.json").write_text(json.dumps({"mode": "final", "status": "started"}), "utf-8")
    with pytest.raises(RuntimeError, match="no FINAL-STARTED row"):
        require_started(run, "EXP-107-final", log)
    log.write_text(f"| EXP-107-final | x | FINAL-STARTED: ... | run `{run.name}` | — |\n", "utf-8")
    require_started(run, "EXP-107-final", log)
    with pytest.raises(RuntimeError):
        require_started(run, "EXP-106-final", log)


def test_final_module_does_not_load_xgboost():
    """The freeze reads .venv-torch's library versions through sprint4.final (D40)."""
    code = ("import sys; import vaultic.sprint4.final as f; f.library_versions(); "
            "print('xgboost' in sys.modules)")  # fmt: skip
    env = {"PYTHONPATH": str(REPO_ROOT / "src"), "SYSTEMROOT": __import__("os").environ.get(
        "SYSTEMROOT", "")}  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         check=True)  # fmt: skip
    assert out.stdout.strip() == "False"
