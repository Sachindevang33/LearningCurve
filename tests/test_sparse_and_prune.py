"""Part 3/4: sanity tests for the pruner and the sparse-aware forward path."""

from __future__ import annotations

import numpy as np

from engine import Tensor
from nn import MLP
from optim import Adam
from prune import Pruner, CubicSchedule, build_criterion, SparseInference
from train import make_spirals, Trainer


def _train(regrowth=False, criterion="saliency", sparsity=0.8, epochs=25):
    data = make_spirals(n_per_class=120, n_classes=3, seed=0)
    model = MLP([2, 32, 32, 3], activation="relu", seed=0)
    opt = Adam(model.parameters(), lr=1e-2)
    sched = CubicSchedule(final_sparsity=sparsity, start_frac=0.1, end_frac=0.7)
    pruner = Pruner(model, build_criterion(criterion), sched, frequency=15, regrowth=regrowth)
    Trainer(model, opt, pruner, seed=0).fit(data, epochs=epochs, verbose=False)
    return model, pruner, data


def test_reaches_target_sparsity():
    _, pruner, _ = _train(sparsity=0.8)
    assert abs(pruner.current_sparsity() - 0.8) < 0.02


def test_regrowth_preserves_density():
    _, pruner, _ = _train(regrowth=True, sparsity=0.8)
    assert abs(pruner.current_sparsity() - 0.8) < 0.02


def test_raw_weights_are_genuinely_zero():
    """'Sparsity' must be real zeros in the raw weights, not just small ones."""
    model, pruner, _ = _train(sparsity=0.9)
    for layer in model.linear_layers():
        pruned = layer.weight.mask == 0.0
        assert np.all(layer.weight.data[pruned] == 0.0)


def test_sparse_forward_matches_dense():
    model, _, data = _train(sparsity=0.9)
    dense = model(Tensor(data.x_test)).data
    sparse = SparseInference(model).forward(data.x_test)
    assert np.max(np.abs(dense - sparse)) < 1e-9


def test_flop_ratio_tracks_sparsity():
    model, pruner, data = _train(sparsity=0.9)
    rep = SparseInference(model).flop_report(n=data.x_test.shape[0])
    # FLOP ratio should be close to (1 - sparsity).
    assert abs(rep["flop_ratio"] - (1.0 - rep["sparsity"])) < 1e-6
    assert rep["flop_ratio"] < 0.2
