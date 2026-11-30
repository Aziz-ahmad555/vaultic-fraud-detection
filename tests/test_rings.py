"""Fraud-ring module (D249 section 3, D250, D251): a 10-row example worked by hand.

Label delay L = 1 day, window 30 days, at least 3 uids per ring. Times are day * 86400 + 100 s, so
a row of day k has a label known from the start of day k + 2 on.

row  day  uid  card  device  fraud
r0   1    A    c1    -       0
r1   1    B    c1    -       1
r2   2    C    c1    -       0
r3   2    D    c3    dv1     0
r4   3    E    c4    dv1     0
r5   3    F    c2    -       0
r6   4    A    c1    -       0
r7   4    D    c3    dv1     0
r8   5    G    c5    -       0
r9   5    B    c1    -       0

Rings (primary variant, no hubs):
- day 2: window = day 1, card c1 has A and B only, so there is no ring.
- day 3: c1 links {A, B, C}. Density 3 / (3 x 1) = 1. Known labels by the start of day 3 are
  r0 and r1, so the fraud share is 1 / 2. Every uid is new, so growth is 1. {D} with c3 and dv1
  has one uid.
- day 4: c1 links {A, B, C}; dv1 links {D, E} only (2 uids, no ring). Known labels are r0-r3
  (A, B, C contribute r0, r1, r2), so the share is 1 / 3.
- day 5: same ring and share; r6 (day 4) is not yet known.

Rank normalisation over these three rings: share 1/2 -> 1, 1/3 -> 2/3; density and growth are
always 1 -> 1. So the day-4 and day-5 scores are (2/3 + 1 + 1) / 3 = 8/9.
Transactions in a ring of their own day: r6 (A, day 4) and r9 (B, day 5).
"""

import numpy as np
import pandas as pd
import pytest

from vaultic.data.load import SECONDS_PER_DAY
from vaultic.features.rings import RankNormaliser, daily_rings, ring_features

D = SECONDS_PER_DAY
BIG = 1e9


def _example():
    days = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(10),
            "TransactionDT": [d * D + 100 for d in days],
            "isFraud": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "card1": ["c1", "c1", "c1", "c3", "c4", "c2", "c1", "c3", "c5", "c1"],
            "DeviceInfo": [None, None, None, "dv1", "dv1", None, None, "dv1", None, None],
            "DeviceType": [None, None, None, "desktop", "desktop", None, None, "desktop", None,
                           None],  # fmt: skip
            "addr1": np.nan,
            "addr2": np.nan,
            "P_emaildomain": None,
            "R_emaildomain": None,
        }
    )
    uid = pd.Series(["A", "B", "C", "D", "E", "F", "A", "D", "G", "B"])
    return df, uid


def test_rings_by_hand():
    df, uid = _example()
    rings, members = daily_rings(df, uid, BIG, "primary", label_delay_days=1, window_days=30)
    assert rings["day"].tolist() == [3, 4, 5]
    assert rings["uids"].tolist() == [3, 3, 3]
    assert rings["entities"].tolist() == [1, 1, 1]
    assert rings["density"].tolist() == [1.0, 1.0, 1.0]
    assert rings["growth"].tolist() == [1.0, 1.0, 1.0]
    np.testing.assert_allclose(rings["fraud_share"], [1 / 2, 1 / 3, 1 / 3])
    assert rings["known"].tolist() == [2, 3, 3]
    for d in (3, 4, 5):
        assert sorted(members.loc[members["day"] == d, "uid"]) == ["A", "B", "C"]


def test_ring_features_by_hand():
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "primary", label_delay_days=1, window_days=30)
    norm = RankNormaliser.fit(rings, last_train_day=5)
    out = ring_features(df, uid, BIG, norm, "primary", label_delay_days=1, window_days=30)
    assert out["r_in_ring"].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 1]
    np.testing.assert_allclose(out["r_score"].to_numpy()[[6, 9]], [8 / 9, 8 / 9])
    assert out["r_uids"].to_numpy()[[6, 9]].tolist() == [3, 3]
    assert out.drop(index=[6, 9])[["r_score", "r_uids"]].isna().all().all()  # missing stays missing
    assert "r_flagged" not in out


def test_flagged_ring_feature_uses_the_frozen_threshold():
    """D258 (S1): r_flagged = r_score >= threshold; rows outside rings are 0, not missing."""
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "primary", label_delay_days=1, window_days=30)
    norm = RankNormaliser.fit(rings, last_train_day=5)
    kw = dict(label_delay_days=1, window_days=30)
    low = ring_features(df, uid, BIG, norm, "primary", flag_threshold=8 / 9, **kw)
    high = ring_features(df, uid, BIG, norm, "primary", flag_threshold=0.9, **kw)
    assert low["r_flagged"].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 1]
    assert high["r_flagged"].tolist() == [0] * 10


def test_hub_entities_are_left_out():
    """c1 has 3 distinct uids before day 3 and day 4: above a threshold of 2 it is a hub."""
    df, uid = _example()
    rings, _ = daily_rings(df, uid, 2, "primary", label_delay_days=1, window_days=30)
    assert rings.empty


def test_device_variant_ignores_card_links():
    """D250 (i): only dv1 links uids (D and E), so no ring has 3 uids."""
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "device", label_delay_days=1, window_days=30)
    assert rings.empty


def test_window_drops_old_transactions():
    """With a 1-day window, day 4 sees only day 3 (E, F: no shared entity), so no ring then."""
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "primary", label_delay_days=1, window_days=1)
    assert rings.empty


def test_label_delay_30_hides_every_label():
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "primary", label_delay_days=30, window_days=30)
    assert rings["known"].tolist() == [0, 0, 0]
    assert rings["fraud_share"].tolist() == [0.0, 0.0, 0.0]  # D251: no known label -> 0


def test_normaliser_refuses_rings_after_the_training_period():
    df, uid = _example()
    rings, _ = daily_rings(df, uid, BIG, "primary", label_delay_days=1, window_days=30)
    with pytest.raises(ValueError, match="training-day rings only"):
        RankNormaliser.fit(rings, last_train_day=4)


def test_unsorted_rows_are_refused():
    df, uid = _example()
    with pytest.raises(ValueError, match="sorted"):
        daily_rings(df.iloc[::-1], uid.iloc[::-1], BIG)


def test_unknown_variant_is_refused():
    df, uid = _example()
    with pytest.raises(ValueError, match="variant"):
        daily_rings(df, uid, BIG, "email")


def test_flag_threshold_rule_by_hand():
    """D249: highest lift among thresholds flagging >= min rows; ties to the higher threshold.

    10 rows, base fraud rate 3/10. Scores (label): .9 (1), .8 (0), .8 (1), .5 (0), .5 (1), NaN x5.
    Candidates with >= 2 flagged: >= .8 -> 3 rows, 2 frauds, lift (2/3)/(3/10) = 2.22;
    >= .5 -> 5 rows, 3 frauds, lift 2.0. Best: .8."""
    from vaultic.reports.rings_dev import choose_flag_threshold

    score = [0.9, 0.8, 0.8, 0.5, 0.5] + [np.nan] * 5
    label = [1, 0, 1, 0, 1, 0, 0, 0, 0, 0]
    out = choose_flag_threshold(score, label, min_flagged=2)
    assert out["threshold"] == 0.8 and out["flagged"] == 3 and out["frauds"] == 2
    np.testing.assert_allclose(out["lift"], (2 / 3) / 0.3)
    # with min 1 the single .9 row (lift 1 / .3) wins
    assert choose_flag_threshold(score, label, min_flagged=1)["threshold"] == 0.9


def test_flag_threshold_ties_go_to_the_higher_threshold():
    """>= .9 flags 2 rows with 1 fraud; >= .5 flags 4 rows with 2 frauds: same lift -> .9."""
    from vaultic.reports.rings_dev import choose_flag_threshold

    out = choose_flag_threshold([0.9, 0.9, 0.5, 0.5, np.nan], [1, 0, 1, 0, 0], min_flagged=2)
    assert out["threshold"] == 0.9


def test_flag_threshold_none_when_too_few_rows():
    from vaultic.reports.rings_dev import choose_flag_threshold

    out = choose_flag_threshold([0.9, np.nan], [1, 0], min_flagged=50)
    assert out["threshold"] is None and out["flagged"] == 0
