"""GraphSAGE view (D249 section 2, D253, D254). Runs in .venv-torch only (skipped elsewhere).

Uses the 5-row example of tests/test_graph_sampler.py."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from test_graph_sampler import _example  # noqa: E402

from vaultic.views.gnn import (  # noqa: E402
    GnnParams,
    SageView,
    TxPreprocessor,
    predict,
    to_tensors,
    train_gnn,
)
from vaultic.views.graph_sampler import TemporalGraph  # noqa: E402


def _setup(seed=0):
    df, uid = _example()
    g = TemporalGraph.from_frame(df, uid)
    X = np.random.default_rng(seed).normal(size=(5, 3)).astype(np.float32)
    return df, g, X


def test_preprocessor_uses_training_statistics_and_flags_missing():
    train = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    p = TxPreprocessor().fit(train)
    out = p.transform(np.array([[3.0, np.nan], [100.0, 3.0]]))
    assert out.shape == (2, 3)  # 2 standardised columns + 1 missing flag (column 2 only)
    assert out[0, 0] == pytest.approx(0.0) and out[0, 1] == 0.0 and out[0, 2] == 1.0
    assert out[1, 0] == pytest.approx((p.hi[0] - p.mean[0]) / p.sd[0])  # clipped to train range


def test_forward_shapes_and_a_training_step():
    df, g, X = _setup()
    torch.manual_seed(0)
    model = SageView(3, 8, 0.0)
    t = to_tensors(g.sample(np.arange(5)), X, g)
    logits = model(t)
    assert logits.shape == (5,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones(5))
    loss.backward()
    assert all(p.grad is not None for p in model.nb_hop.parameters())


def test_later_rows_cannot_change_an_earlier_score():
    """Changing the features of r4 (t = 40) must not change the score of r2 (t = 30), whose
    subgraph holds only r0 and r1; changing r0 must change it."""
    df, g, X = _setup()
    torch.manual_seed(0)
    model = SageView(3, 8, 0.0).eval()
    params = GnnParams(batch_size=8)
    base = predict(model, g, X, np.array([2]), params)
    later = X.copy()
    later[4] += 10.0
    later[3] += 10.0  # same second as r2: not history either
    np.testing.assert_array_equal(base, predict(model, g, later, np.array([2]), params))
    earlier = X.copy()
    earlier[0] += 10.0
    assert not np.array_equal(base, predict(model, g, earlier, np.array([2]), params))


def test_train_gnn_runs_and_keeps_the_best_epoch():
    df, g, X = _setup()
    y = df["isFraud"].to_numpy()
    params = GnnParams(hidden=8, batch_size=2, max_epochs=3, patience=5)
    model, info = train_gnn(g, X, y, np.arange(5), np.arange(5), params, seed=0, log=lambda m: None)
    assert len(info["epochs"]) == 3
    assert info["best_val_pr_auc"] == max(e["val_pr_auc"] for e in info["epochs"])


def test_gnn_search_space_is_the_logged_one():
    """D254: hidden {32, 64, 128}, lr 1e-4..3e-3 (log), weight decay 1e-6..1e-3 (log),
    dropout 0..0.4; batch size, fanout, epochs, patience fixed."""
    import optuna

    from vaultic.views.gnn_dev import suggest_gnn_params

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        p = suggest_gnn_params(study.ask())
        assert p.hidden in (32, 64, 128) and 1e-4 <= p.lr <= 3e-3
        assert 1e-6 <= p.weight_decay <= 1e-3 and 0.0 <= p.dropout <= 0.4
        assert (p.batch_size, p.fanout, p.max_epochs, p.patience) == (1024, (10, 5), 6, 2)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_deleting_later_rows_leaves_earlier_scores_unchanged(k):
    """D249 section 4 (review S5): a graph built on rows < k scores those rows exactly as the
    graph built on all rows does (node codes change when rows go; scores must not)."""
    df, g, X = _setup()
    torch.manual_seed(0)
    model = SageView(3, 8, 0.0).eval()
    params = GnnParams(batch_size=8)
    full = predict(model, g, X, np.arange(k), params)
    df_k, uid = df.iloc[:k], _example()[1].iloc[:k]
    g_k = TemporalGraph.from_frame(df_k, uid)
    np.testing.assert_array_equal(full, predict(model, g_k, X[:k], np.arange(k), params))
