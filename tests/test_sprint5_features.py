"""Sprint 5 (D260, D262): TabFormer T5 and graph features.

1. graph_features (per-type edge features + the closed-form star structure) equals graph.py's
   own build_graph_features, run with the TabFormer entity types, for settings A, B and C.
2. T5 on a hand-made 10-row example with known answers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.features import graph
from vaultic.sprint5 import features as f5

DAY = SECONDS_PER_DAY
TYPES = ("card", "merchant", "location")


def _random_tabformer(n=400, users=9, days=80, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    user = rng.integers(0, users, n)
    card_no = rng.integers(0, 3, n)
    t = np.sort(rng.integers(0, days * DAY, n))
    t[5] = t[4]  # same-second rows are not each other's history
    loc = rng.choice(["A|CA|1", "B|CA|2", "C|NY|3", "D|TX|4", None], n).astype(object)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": t.astype(np.int64),
            "isFraud": (rng.random(n) < 0.15).astype(np.int8),
            "uid": user.astype(str),
            "card": [f"{u}_{c}" for u, c in zip(user, card_no, strict=True)],
            "merchant": rng.choice([f"m{i}" for i in range(12)], n),
            "location": loc,
        }
    )
    df["day"] = df["TransactionDT"] // DAY
    return df


@pytest.fixture
def graph_tabformer_schema(monkeypatch):
    """graph.py with the TabFormer entity types (its own definitions, nothing else changed)."""
    monkeypatch.setattr(graph, "ENTITY_COLUMNS", {t: [t] for t in TYPES})
    monkeypatch.setattr(graph, "EMAIL_COLUMNS", [])
    monkeypatch.setattr(graph, "FEATURE_TYPES", TYPES)
    monkeypatch.setattr(graph, "NONHUB_TYPES", TYPES)


@pytest.mark.parametrize("delay", [0, 7, 30])
@pytest.mark.parametrize("setting", ["A", "B", "C"])
def test_graph_features_equal_graph_py(graph_tabformer_schema, setting, delay):
    df = _random_tabformer()
    uid = df["uid"]
    hubs = None
    if setting == "C":
        train = (df["day"] < 40).to_numpy()
        hubs = f5.fit_hub_thresholds(df, train, TYPES, int(df.loc[train, "TransactionDT"].max()))
        # graph.py's own fit on the same rows gives the same thresholds
        assert hubs == graph._fit_hub_thresholds(df[train], uid[train], graph.HUB_QUANTILE, 39)
    want = graph.build_graph_features(df, uid, setting, delay, 30, seed=0, hub_thresholds=hubs)
    got = f5.graph_features(df, setting, TYPES, delay, 30, hub_thresholds=hubs)
    want = want.reset_index(drop=True)
    assert list(got.columns) == list(want.columns)
    for c in got.columns[1:]:
        np.testing.assert_allclose(got[c].to_numpy(float), want[c].to_numpy(float), rtol=1e-6,
                                   equal_nan=True, err_msg=c)  # fmt: skip
    assert got["g_comp_fraud_rate"].notna().mean() > 0.3  # the comparison is not vacuous


def test_entity_subsets_drop_the_other_types(graph_tabformer_schema):
    df = _random_tabformer()
    got = f5.graph_features(df, "C", ("card",), 30)
    assert not any("merchant" in c or "location" in c for c in got.columns)
    full = f5.graph_features(df, "C", TYPES, 30)
    pd.testing.assert_series_equal(got["g_fraud_rate_card"], full["g_fraud_rate_card"])


def test_star_shortcut_refuses_a_shared_card():
    df = _random_tabformer()
    df.loc[0, "card"] = df.loc[df["uid"] != df.loc[0, "uid"], "card"].iloc[0]
    with pytest.raises(ValueError):
        f5.star_structure(df, "C", 30, 30)


def test_hub_thresholds_refuse_rows_after_training():
    df = _random_tabformer()
    train = np.ones(len(df), bool)
    with pytest.raises(ValueError):
        f5.fit_hub_thresholds(df, train, TYPES, last_time=int(df["TransactionDT"].max()) - 1)


def _t5_rows() -> pd.DataFrame:
    h = 3600
    rows = [  # card, time, amount, merchant, mcc, location, chip, errors, state
        ("1_0", 0 * DAY + 10 * h, 10.0, "m1", "5411", "A|CA|1", "Swipe", None, "CA"),
        ("1_0", 0 * DAY + 10 * h, 20.0, "m2", "5411", "A|CA|1", "Swipe", None, "CA"),
        ("1_0", 1 * DAY + 10 * h, 30.0, "m1", "5300", None, "Online", "Bad PIN", None),
        ("2_0", 2 * DAY + 0 * h, 5.0, "m1", "5411", "B|NY|2", "Chip", None, "NY"),
        ("1_0", 5 * DAY + 10 * h, 40.0, "m3", "5300", "A|CA|1", "Chip", None, "CA"),
        ("2_0", 9 * DAY + 0 * h, 15.0, "m1", "5411", "B|NY|2", "Chip", None, "NY"),
        ("1_0", 20 * DAY + 10 * h, 100.0, "m1", "5411", "A|CA|1", "Swipe", None, "CA"),
        ("2_0", 40 * DAY + 0 * h, 1.0, "m9", "9999", "Z|ZZ|9", "Swipe", None, "ZZ"),
        ("1_0", 40 * DAY + 11 * h, 50.0, "m1", "5411", "A|CA|1", "Swipe", None, "CA"),
        ("1_0", 41 * DAY + 10 * h, 60.0, "m1", "5411", None, "Online", None, None),
    ]
    df = pd.DataFrame(rows, columns=["card", "TransactionDT", "TransactionAmt", "merchant", "mcc",
                                     "location", "use_chip", "errors", "merchant_state"])  # fmt: skip
    df["TransactionID"] = np.arange(len(df))
    df["TransactionDT"] = df["TransactionDT"].astype(np.int64)
    return df


def test_t5_known_answers():
    df = _t5_rows()
    train = np.arange(len(df)) < 7  # rows 0-6 are the training period
    out = f5.t5_features(df, train)
    # rows 0 and 1 share a second: neither is the other's history
    assert out["n_prev"].tolist() == [0, 0, 2, 0, 3, 1, 4, 2, 5, 6]
    # window [t - 1 day, t): rows 0-1 lie exactly 1 day before row 2 and are counted
    assert out["n_1d"].tolist()[:3] == [0, 0, 2]
    assert out["mean_amt_1d"].iloc[2] == pytest.approx(15.0)
    assert out["n_7d"].iloc[4] == 3 and out["mean_amt_7d"].iloc[4] == pytest.approx(20.0)
    assert out["n_30d"].iloc[6] == 4 and np.isnan(out["mean_amt_1d"].iloc[6])
    assert out["secs_since_prev"].iloc[4] == pytest.approx(4 * DAY)
    assert np.isnan(out["secs_since_prev"].iloc[0])
    assert out["amt_over_past_mean"].iloc[4] == pytest.approx(40.0 / 20.0)
    assert out["new_merchant"].tolist() == [1, 1, 0, 1, 1, 0, 0, 1, 0, 0]
    assert out["new_mcc"].tolist() == [1, 1, 1, 1, 0, 0, 0, 1, 0, 0]
    assert np.isnan(out["new_location"].iloc[2]) and np.isnan(out["new_location"].iloc[9])
    assert out["new_location"].iloc[4] == 0 and out["new_location"].iloc[0] == 1
    # frequency encoders see training rows only: m9 / 9999 / ZZ (row 7) are unseen -> 0
    assert out["freq_merchant"].iloc[7] == 0 and out["freq_mcc"].iloc[7] == 0
    assert out["freq_merchant"].iloc[8] == 5  # m1 appears 5 times in rows 0-6
    assert out["freq_errors"].iloc[0] == 6  # missing counted as its own value (6 of 7)
    assert out["has_error"].tolist()[2] == 1 and out["has_error"].iloc[0] == 0
    assert out["hour"].iloc[0] == 10 and out["weekday"].iloc[3] == 2
    assert out["log_amt"].iloc[0] == pytest.approx(np.log1p(10.0))


def test_t5_refuses_unsorted_rows():
    df = _t5_rows().iloc[::-1]
    with pytest.raises(ValueError):
        f5.t5_features(df, np.ones(len(df), bool))
