"""E6 feature files (features/graph_settings.py, D250, D256) on the 10-row example of
tests/test_graph.py."""

import numpy as np
import pandas as pd
import pytest
from test_graph import _example

from vaultic.features import sets
from vaultic.features.graph import build_graph_features
from vaultic.features.graph_settings import (
    GRAPH_KINDS,
    dropped_type_columns,
    restrict_entities,
    with_hub_feature,
)


def _build(entity_set, setting="C", n=None):
    df, uid = _example()
    if n is not None:
        df, uid = df.iloc[:n], uid.iloc[:n]
    sub = restrict_entities(df, entity_set)
    f = build_graph_features(sub, uid, setting=setting, label_delay_days=1, window_days=30)
    return f.drop(columns=dropped_type_columns(f.columns, entity_set))


def test_device_only_keeps_device_features_and_device_paths():
    full, dev = _build("primary"), _build("device")
    assert not [c for c in dev.columns if c.endswith(("_card", "_email", "_address"))]
    for c in [c for c in dev.columns if c.endswith("_device")]:
        np.testing.assert_array_equal(dev[c].to_numpy(), full[c].to_numpy())
    # known earlier frauds through device D1 only (L = 1 day): r0 and r7 are the frauds
    assert dev["g_twohop_fraud"].tolist() == [0, 0, 1, 1, 0, 0, 1, 1, 2, 0]
    assert not np.array_equal(dev["g_twohop_fraud"], full["g_twohop_fraud"])


def test_card_device_keeps_card_and_device_only():
    cd = _build("card_device")
    kinds = {c.rsplit("_", 1)[1] for c in cd.columns if c.startswith("g_deg_tx_")}
    assert kinds == {"card", "device"}


@pytest.mark.parametrize("entity_set", ["device", "card_device"])
def test_setting_c_entity_sets_truncating_the_future_changes_nothing(entity_set):
    """Leakage: features of rows 0-7 do not change when the later rows 8-9 are removed."""
    full, cut = _build(entity_set), _build(entity_set, n=8)
    pd.testing.assert_frame_equal(full.iloc[:8], cut, check_dtype=False)


def test_kinds_have_feature_sets_and_the_hub_feature_only_in_c_primary():
    for kind in GRAPH_KINDS:
        assert sets.EXTRA_FEATURES["b5_" + kind.replace("-", "_")] == (kind,)
    assert sets.EXTRA_FEATURES["b5_graph_C"] == ("graph",)
    hub = {k for k in GRAPH_KINDS if with_hub_feature(k)}
    assert hub == {"graph-C-L0", "graph-C-L7", "graph-C-L60"}
    assert GRAPH_KINDS["graph-A"] == ("A", "primary", 30)
    assert GRAPH_KINDS["graph-B-L60"] == ("B", "primary", 60)
