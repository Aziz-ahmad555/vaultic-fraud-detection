"""Sprint 5 E13 (D260 section 2, D263): alarm scoring, the H4 rule and the injections."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vaultic.sprint5 import e13


def test_score_alarms_injected_and_none():
    r = e13.score_alarms([130, 150, 156, 170, 190], start=155, first=128, last=182, injected=True)
    assert r == {"delay_days": 1.0, "missed": False, "false_alarms": 2, "observed_days": 27,
                 "false_alarms_per_day": 2 / 27}  # fmt: skip
    m = e13.score_alarms([130], start=155, first=128, last=182, injected=True)
    assert m["missed"] and m["delay_days"] is None
    n = e13.score_alarms([128, 182, 183], start=155, first=128, last=182, injected=False)
    assert n == {"false_alarms": 2, "observed_days": 55, "false_alarms_per_day": 2 / 55}


def _res(psi_delays, adwin_delays, psi_fa, adwin_fa):
    out = {"none": [{"feature_psi": {"false_alarms_per_day": psi_fa},
                     "adwin_L30": {"false_alarms_per_day": adwin_fa}}]}  # fmt: skip
    for s, p, a in zip(["amount_shift", "new_email_domain", "velocity_mimicry"], psi_delays,
                       adwin_delays, strict=True):  # fmt: skip
        out[s] = [{"feature_psi": {"delay_days": p}, "adwin_L30": {"delay_days": a}}]
    return out


def test_h4_rule():
    assert e13.h4(_res([1, 2, None], [5, 5, 5], 0.1, 0.1))["supported"]  # 2 of 3, equal FA
    assert not e13.h4(_res([1, None, None], [5, 5, 5], 0.0, 0.1))["supported"]  # 1 of 3
    assert not e13.h4(_res([1, 2, 3], [5, 5, 5], 0.2, 0.1))["supported"]  # more false alarms
    # missed by both counts as infinite == infinite: not "earlier"
    assert e13.h4(_res([None, 1, 1], [None, 5, 5], 0.0, 0.0))["psi_earlier_on"] == 2


def _frame(n=60):
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(10), n // 10)
    df = pd.DataFrame({"day": day, "isFraud": (rng.random(n) < 0.3).astype(int),
                       "P_emaildomain": pd.Categorical(rng.choice(["a.com", "b.com", None], n))})  # fmt: skip
    base = pd.DataFrame({c: rng.random(n) for c in e13.VELOCITY_COLUMNS})
    return df, base


def test_velocity_mimicry_changes_only_late_fraud_rows():
    df, base = _frame()
    _, b, rows = e13.inject("velocity_mimicry", df, base, None, None, 6, 0, {})
    late_fraud = np.flatnonzero((df["day"] >= 6) & (df["isFraud"] == 1))
    assert sorted(rows.tolist()) == late_fraud.tolist()
    unchanged = np.setdiff1d(np.arange(len(df)), late_fraud)
    pd.testing.assert_frame_equal(b.iloc[unchanged], base.iloc[unchanged])
    legit_late = base[(df["day"] >= 6).to_numpy() & (df["isFraud"] == 0).to_numpy()]
    for i in late_fraud:  # each donor is a legitimate row of the same day
        same_day = legit_late[(df["day"].iloc[legit_late.index] == df["day"].iloc[i]).to_numpy()]
        assert (same_day == b.iloc[i]).all(axis=1).any()


def test_new_email_domain_keeps_every_existing_code(monkeypatch):
    df, base = _frame()
    monkeypatch.setattr(e13, "base_features", lambda d, u, s: base)
    out, _, rows = e13.inject("new_email_domain", df, base, None, None, 6, 0, {})
    old = df["P_emaildomain"].cat.codes.to_numpy()
    new = out["P_emaildomain"].cat.codes.to_numpy()
    keep = np.setdiff1d(np.arange(len(df)), rows)
    assert (new[keep] == old[keep]).all()
    assert (new[rows] == len(df["P_emaildomain"].cat.categories)).all()  # the appended code
    assert ((df["day"].to_numpy()[rows] >= 6) & (df["isFraud"].to_numpy()[rows] == 1)).all()
