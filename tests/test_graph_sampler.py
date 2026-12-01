"""Strictly temporal sampler for the GraphSAGE view (D249 section 2, D253): a hand example and
real-data no-future-information tests. NumPy only: runs in the main venv, no torch needed.

row  time  uid  card  email
r0   10    A    c1    a.com
r1   20    B    c1    b.com
r2   30    C    c1    a.com
r3   30    D    c2    a.com   (same second as r2: not history for r2)
r4   40    A    c1    a.com
"""

import numpy as np
import pandas as pd
import pytest

from vaultic.views.graph_sampler import TemporalGraph


def _example():
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(5),
            "TransactionDT": [10, 20, 30, 30, 40],
            "isFraud": [0, 1, 0, 0, 0],
            "card1": ["c1", "c1", "c1", "c2", "c1"],
            "addr1": np.nan,
            "addr2": np.nan,
            "P_emaildomain": ["a.com", "b.com", "a.com", "a.com", "a.com"],
            "R_emaildomain": None,
            "DeviceInfo": None,
            "DeviceType": None,
        }
    )
    return df, pd.Series(["A", "B", "C", "D", "A"])


def _named(g, b):
    """Batch as readable (seed row, entity node, hop-1 rows) tuples."""
    out = []
    for e, node in enumerate(b.ent_node):
        hop1 = b.hop1_row[b.hop1_ent_idx == e].tolist()
        out.append((int(b.seed_row[b.ent_seed_idx[e]]), g.nodes[node], hop1))
    return out


def test_hop1_is_strictly_earlier_and_most_recent():
    df, uid = _example()
    g = TemporalGraph.from_frame(df, uid)
    card = g.nodes[g.node_type == 0][0]  # the c1 key as build_edges writes it
    assert _named(g, g.sample([4, 2])) == [
        (4, card, [0, 1, 2]),
        (4, "email:a.com", [0, 2, 3]),
        (4, "uid:A", [0]),
        (2, card, [0, 1]),
        (2, "email:a.com", [0]),  # r3 has the same second: excluded
        (2, "uid:C", []),
    ]
    # fanout 2 keeps the two most recent (ties at t = 30 ordered by row)
    assert [h for _, _, h in _named(g, g.sample([4], fanout=(2, 5)))] == [[1, 2], [2, 3], [0]]


def test_hop2_takes_entities_of_hop1_rows_in_type_order():
    df, uid = _example()
    g = TemporalGraph.from_frame(df, uid)
    b = g.sample([2], fanout=(10, 2))
    r1 = int(np.flatnonzero(b.hop1_row == 1)[0])
    names = [g.nodes[n] for n in b.hop2_node[b.hop2_hop1_idx == r1]]
    assert names[1] == "email:b.com" and names[0].startswith("card:")  # card, then email; uid cut


def test_labels_are_never_read():
    df, uid = _example()
    a = TemporalGraph.from_frame(df, uid).sample(np.arange(5))
    flipped = df.assign(isFraud=1 - df["isFraud"])
    b = TemporalGraph.from_frame(flipped, uid).sample(np.arange(5))
    for f in a.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_unsorted_rows_are_refused():
    df, uid = _example()
    with pytest.raises(ValueError, match="sorted"):
        TemporalGraph.from_frame(df.iloc[::-1], uid.iloc[::-1])


# ---- real data -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["real_50k", "real_days_1_75"])
def test_real_sampler_strictly_past_and_truncation(name):
    from test_leakage import GRAPH_DATASETS, _graph_data

    if not GRAPH_DATASETS[name].exists():
        pytest.skip(f"{GRAPH_DATASETS[name].name} not available")
    df, uid = _graph_data(name)
    g = TemporalGraph.from_frame(df, uid)
    rng = np.random.default_rng(0)
    seeds = np.sort(rng.choice(len(df), size=2000, replace=False))
    b = g.sample(seeds)
    seed_t = b.seed_time[b.ent_seed_idx][b.hop1_ent_idx]
    assert len(b.hop1_row) > 0
    assert (g.times[b.hop1_row] < seed_t).all()  # strictly before the seed's time
    assert (b.hop1_row != b.seed_row[b.ent_seed_idx][b.hop1_ent_idx]).all()  # never itself
    # truncation: a graph built only from rows up to t gives the same subgraphs for seeds <= t
    cut_time = int(df["TransactionDT"].quantile(0.6))
    keep = (df["TransactionDT"] <= cut_time).to_numpy()
    g_cut = TemporalGraph.from_frame(df[keep], uid[keep])
    early = seeds[seeds < keep.sum()]
    full, cut = g.sample(early), g_cut.sample(early)
    np.testing.assert_array_equal(full.hop1_row, cut.hop1_row)
    np.testing.assert_array_equal(full.hop1_ent_idx, cut.hop1_ent_idx)
    np.testing.assert_array_equal(g.nodes[full.ent_node], g_cut.nodes[cut.ent_node])
    np.testing.assert_array_equal(g.nodes[full.hop2_node], g_cut.nodes[cut.hop2_node])
    np.testing.assert_array_equal(full.hop2_hop1_idx, cut.hop2_hop1_idx)
