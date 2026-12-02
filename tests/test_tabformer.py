"""Sprint 5 (D260): TabFormer loader, subsample and split on a hand-made 10-row archive."""

from __future__ import annotations

import io
import tarfile

import numpy as np
import pandas as pd
import pytest

from vaultic.data import tabformer as tf

HEADER = (
    "User,Card,Year,Month,Day,Time,Amount,Use Chip,Merchant Name,Merchant City,"
    "Merchant State,Zip,MCC,Errors?,Is Fraud?\n"
)
ROWS = [
    "0,0,2002,9,1,06:21,$134.09,Swipe Transaction,111,La Verne,CA,91750.0,5300,,No",
    "0,0,2002,9,1,06:42,$38.48,Swipe Transaction,222,Monterey Park,CA,91754.0,5411,,No",
    "1,0,2002,9,1,06:00,$-77.00,Online Transaction,333,ONLINE,,,4829,Bad PIN,Yes",
    "2,1,2002,9,2,00:00,$5.00,Chip Transaction,111,La Verne,CA,91750.0,5300,,No",
    "0,1,2002,9,3,12:00,$10.00,Chip Transaction,111,La Verne,CA,91750.0,5300,,No",
    "1,0,2002,9,4,13:30,$20.00,Chip Transaction,444,Paris,France,,5812,,Yes",
    "2,1,2002,9,5,08:15,$7.50,Swipe Transaction,222,Monterey Park,CA,91754.0,5411,,No",
    "3,0,2002,9,6,09:00,$1.00,Swipe Transaction,111,La Verne,CA,91750.0,5300,,No",
    "3,0,2002,9,7,09:00,$2.00,Swipe Transaction,111,La Verne,CA,91750.0,5300,,No",
    "3,0,2002,9,8,09:00,$3.00,Swipe Transaction,111,La Verne,CA,91750.0,5300,,No",
]


@pytest.fixture
def archive(tmp_path):
    data = (HEADER + "\n".join(ROWS) + "\n").encode()
    path = tmp_path / "transactions.tgz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(tf.MEMBER)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return path


def test_user_row_counts(archive):
    counts = tf.user_row_counts(archive)
    assert counts.to_dict() == {0: 3, 1: 2, 2: 2, 3: 3}


def test_select_users_is_seeded_whole_users_and_capped():
    counts = pd.Series({0: 3, 1: 2, 2: 2, 3: 3})
    order = np.random.default_rng(0).permutation(np.array([0, 1, 2, 3]))
    chosen = tf.select_users(counts, max_rows=5, seed=0)
    # whole users in the seeded order until the next one would exceed 5 rows
    expected, total = [], 0
    for u in order:
        if total + counts[u] > 5:
            break
        expected.append(u)
        total += counts[u]
    assert chosen.tolist() == sorted(expected)
    assert counts[chosen].sum() <= 5
    assert tf.select_users(counts, max_rows=5, seed=0).tolist() == chosen.tolist()
    assert tf.select_users(counts, max_rows=100).tolist() == [0, 1, 2, 3]


def test_load_users_canonical_columns_and_order(archive):
    df = tf.load_users(np.array([0, 1]), archive)
    assert len(df) == 5 and set(df["User"]) == {0, 1}
    # sorted by time; TransactionID is the row number in the original file
    assert df["TransactionID"].tolist() == [2, 0, 1, 4, 5]
    assert (np.diff(df["TransactionDT"]) >= 0).all()
    first = df.iloc[0]  # user 1, 2002-09-01 06:00, online refund
    expected_dt = (pd.Timestamp("2002-09-01") - tf.ORIGIN).days * 86400 + 6 * 3600
    assert first["TransactionDT"] == expected_dt
    assert first["day"] == expected_dt // 86400
    assert first["TransactionAmt"] == -77.0
    assert first["isFraud"] == 1
    assert pd.isna(first["location"])  # online -> missing, never a fake location
    assert first["errors"] == "Bad PIN"
    assert first["card"] == "1_0" and first["uid"] == "1"
    row0 = df.loc[df["TransactionID"] == 0].iloc[0]
    assert row0["location"] == "La Verne|CA|91750"
    assert pd.isna(row0["errors"])
    paris = df.loc[df["TransactionID"] == 5].iloc[0]
    assert paris["location"] == "Paris|France|"  # foreign rows have no zip
    assert df.loc[df["TransactionID"] == 4, "card"].iloc[0] == "0_1"


def test_time_split_cuts_and_gap():
    day = 86400
    t = np.arange(100) * day  # days 0..99
    split = tf.time_split(t, gap_days=5)
    assert split["train_end"] == 69 * day  # 70% quantile, 'lower'
    assert split["val_start"] == 74 * day
    assert split["val_end"] == 84 * day
    parts = tf.split_labels(t, split)
    assert (parts[:70] == "train").all()
    assert (parts[70:75] == "gap").all()  # train_end < t <= train_end + gap
    assert (parts[75:85] == "val").all()
    assert (parts[85:] == "test").all()


def test_time_split_refuses_a_gap_that_swallows_validation():
    with pytest.raises(ValueError):
        tf.time_split(np.arange(10) * 86400, gap_days=30)
