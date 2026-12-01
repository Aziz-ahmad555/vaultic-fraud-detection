"""Sprint 4 step 7 (D249 section 5): the dashboard routes of services/api/sprint4.py and the
helpers of sprint4/dashboard_data.py, on hand-made files."""

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vaultic.paths import REPO_ROOT
from vaultic.sprint4.dashboard_data import check_same, gnn_scores, scored_rings

DAY = 86_400


def _module():
    if "sprint4_api" in sys.modules:
        return sys.modules["sprint4_api"]
    spec = importlib.util.spec_from_file_location("sprint4_api",
                                                  REPO_ROOT / "services/api/sprint4.py")  # fmt: skip
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rings = pd.DataFrame({
        "variant": ["primary", "primary", "primary", "device"], "day": [160, 160, 161, 160],
        "ring": [0, 1, 0, 0], "uids": [3.0, 4.0, 3.0, 5.0], "entities": [2.0, 3.0, 1.0, 1.0],
        "known": [4.0, 0.0, 2.0, 6.0], "known_fraud": [1.0, 0.0, 0.0, 3.0],
        "fraud_share": [0.25, 0.0, 0.0, 0.5], "density": [0.5, 0.4, 1.0, 1.0],
        "growth": [0.0, 0.5, 0.0, 0.2], "score": [0.4, 0.9, 0.1, 0.8],
        "flagged": [False, True, False, True]})  # fmt: skip
    rings.to_parquet(folder / "rings.parquet", index=False)
    members = pd.DataFrame({"variant": ["primary"] * 7, "day": [160] * 7,
                            "ring": [0, 0, 0, 1, 1, 1, 1],
                            "uid": ["a", "b", "c", "d", "e", "f", "g"]})  # fmt: skip
    members.to_parquet(folder / "members.parquet", index=False)
    pd.DataFrame({"TransactionID": [10, 11], "primary_r_flagged": [1.0, 0.0],
                  "primary_r_score": [0.9, np.nan], "primary_r_uids": [4.0, np.nan],
                  "device_r_flagged": [0.0, 0.0], "device_r_score": [np.nan, np.nan],
                  "device_r_uids": [np.nan, np.nan],
                  "gnn_score": [0.3, 0.05]}).to_parquet(folder / "transactions.parquet", index=False)  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({
        "rings_run": "EXP-130-final/x", "gnn_run": "EXP-107-final/y", "label_delay_days": 30,
        "window_days": 30, "hub_threshold": 212.0,
        "flag_thresholds": {"primary": 0.85, "device": 0.5}, "primary_variant": "primary",
        "test_days": [151, 182]}), "utf-8")  # fmt: skip


@pytest.fixture
def client(tmp_path):
    folder, tables = tmp_path / "s4", tmp_path / "tables"
    _write(folder)
    tables.mkdir()
    for f in ("e6_final.json", "e7_final.json", "exp130_final.json"):
        (tables / f).write_text(json.dumps({"experiment": f}), "utf-8")
    app = FastAPI()
    _module().add_sprint4(app, folder=folder, tables=tables)
    return TestClient(app)


def test_rings_of_the_as_of_day_sorted_by_score(client):
    r = client.get("/api/rings", params={"time": 160 * DAY + 3600, "L": 30}).json()
    assert r["day"] == 160 and r["ringsToday"] == 2 and r["flaggedToday"] == 1
    assert [x["id"] for x in r["rings"]] == [1, 0]  # highest score first
    assert r["rings"][0]["members"] == ["d", "e", "f", "g"] and r["rings"][0]["flagged"]
    assert r["rings"][1]["fraudShare"] == 0.25 and r["delayNote"] is None
    assert r["source"] == "EXP-130-final/x"


def test_rings_other_delay_is_reported_not_applied(client):
    r = client.get("/api/rings", params={"time": 160 * DAY, "L": 7}).json()
    assert r["labelDelayDays"] == 30 and "L = 7 is not applied" in r["delayNote"]
    assert len(r["rings"]) == 2  # same rings


def test_rings_variant_limit_and_outside_test_days(client):
    r = client.get("/api/rings", params={"time": 160 * DAY, "variant": "device"}).json()
    assert [x["customers"] for x in r["rings"]] == [5] and r["rings"][0]["membersTotal"] == 0
    assert client.get("/api/rings", params={"time": 160 * DAY, "variant": "x"}).status_code == 422
    one = client.get("/api/rings", params={"time": 160 * DAY, "limit": 1}).json()
    assert len(one["rings"]) == 1 and one["ringsToday"] == 2
    early = client.get("/api/rings", params={"time": 100 * DAY}).json()
    assert early["rings"] == [] and "test days 151-182" in early["delayNote"]


def test_transaction_ring_badge_and_challenger(client):
    r = client.get("/api/sprint4/transactions/10").json()
    assert r["gnnScore"] == 0.3 and "not part of the evaluated MVAF" in r["gnnLabel"]
    assert r["rings"]["primary"] == {"inRing": True, "flagged": True, "score": 0.9, "customers": 4}
    assert r["rings"]["device"]["inRing"] is False and r["rings"]["device"]["customers"] is None
    assert client.get("/api/sprint4/transactions/99").status_code == 404


def test_results_are_the_committed_tables(client):
    r = client.get("/api/sprint4/results").json()
    assert r["e7"] == {"experiment": "e7_final.json"} and set(r) == {"e6", "e7", "rings"}


def test_routes_say_how_to_build_missing_files(tmp_path):
    app = FastAPI()
    _module().add_sprint4(app, folder=tmp_path / "none", tables=tmp_path)
    c = TestClient(app)
    for url in ("/api/rings?time=0", "/api/sprint4/transactions/1", "/api/sprint4/results"):
        res = c.get(url)
        assert res.status_code == 501
    assert "dashboard_data" in c.get("/api/rings?time=0").json()["detail"]


def test_gnn_scores_mean_over_seeds():
    pred = pd.DataFrame({"TransactionID": [1, 2], "gnn_seed0": [0.2, 0.0], "gnn_seed1": [0.4, 1.0],
                         "xgb_seed0": [9.0, 9.0]})  # fmt: skip
    assert gnn_scores(pred)["gnn_score"].tolist() == pytest.approx([0.3, 0.5])
    with pytest.raises(ValueError):
        gnn_scores(pred.drop(columns=["gnn_seed0", "gnn_seed1"]))


class _Half:
    def transform(self, rings):
        return rings["density"].to_numpy() / 2


def test_scored_rings_keeps_the_days_and_applies_the_frozen_flag():
    rings = pd.DataFrame({"day": [150, 151, 151], "density": [1.0, 1.0, 0.5]})
    out = scored_rings(rings, _Half(), 0.5, range(151, 183))
    assert out["day"].tolist() == [151, 151]
    assert out["score"].tolist() == [0.5, 0.25] and out["flagged"].tolist() == [True, False]


def test_check_same_refuses_a_different_ring_feature():
    stored = pd.DataFrame({"TransactionID": [1, 2], "primary_r_flagged": [1.0, 0.0],
                           "primary_r_score": [0.9, np.nan], "primary_r_uids": [3.0, np.nan]})  # fmt: skip
    fresh = pd.DataFrame({"TransactionID": [1, 2], "r_flagged": [1.0, 0.0],
                          "r_score": [0.9, np.nan], "r_uids": [3.0, np.nan]})  # fmt: skip
    check_same(stored, fresh, "primary")
    with pytest.raises(ValueError, match="r_score"):
        check_same(stored, fresh.assign(r_score=[0.8, np.nan]), "primary")
    with pytest.raises(ValueError, match="test rows"):
        check_same(stored, fresh.iloc[::-1], "primary")
