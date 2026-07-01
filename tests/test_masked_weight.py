"""Part 1 correctness requirement: the engine and optimizer must stay honest
when parameter tensors are masked (frozen to zero) between steps.

These tests pin down four properties and one anti-property:

1. A masked weight contributes exactly zero to the forward pass.
2. A masked weight receives a well-defined gradient: zero (because
   ``d(W * mask)/dW = mask``).
3. The mask-aware optimizer keeps a pruned weight at exactly zero and zeroes its
   Adam moments, so momentum cannot silently drift it.
4. A pruned-then-revived connection restarts from zero weight with zero
   optimizer state (clean revival), not from stale, corrupted state.
5. (Anti-property) With ``honest_masking=False`` the classic bug appears: the
   pruned weight drifts away from zero under stale momentum. This is the bug the
   challenge warns about; we demonstrate we know exactly where it lives.
"""

from __future__ import annotations

import numpy as np

from engine import Tensor, CrossEntropy
from nn import Linear
from optim import Adam
from tests._util import numerical_gradient, max_rel_error


def test_masked_weight_contributes_zero_to_forward():
    np.random.seed(0)
    layer = Linear(4, 3, rng=np.random.RandomState(0))
    x = Tensor(np.random.randn(5, 4))

    full = layer(x).data.copy()
    # Prune the entire first input's connections.
    layer.weight.mask[0, :] = 0.0
    layer.weight.data = layer.weight.data * layer.weight.mask
    pruned = layer(x).data

    # Zeroing input row 0's weights must change the output (it mattered), and
    # the pruned forward must equal a forward computed with those weights truly
    # removed (not approximately).
    manual = x.data @ (layer.weight.data) + layer.bias.data
    assert np.allclose(pruned, manual)
    assert not np.allclose(full, pruned)


def test_masked_weight_receives_zero_gradient():
    np.random.seed(1)
    layer = Linear(4, 3, rng=np.random.RandomState(1))
    layer.weight.mask[:, 0] = 0.0  # prune all connections into output neuron 0
    layer.weight.data = layer.weight.data * layer.weight.mask

    x = Tensor(np.random.randn(6, 4))
    labels = np.array([0, 1, 2, 0, 1, 2])
    logits = layer(x)
    CrossEntropy()(logits, labels).backward()

    # Gradient exists and is exactly zero on masked entries.
    assert layer.weight.grad is not None
    assert np.allclose(layer.weight.grad[:, 0], 0.0)
    # And non-trivial on live entries (otherwise the test proves nothing).
    assert np.abs(layer.weight.grad[:, 1:]).sum() > 0.0


def test_masked_gradient_matches_numerical():
    """The masked weight's zero gradient is the *correct* derivative.

    Because the effective weight is ``W * mask``, perturbing a masked entry of
    ``W`` does not change the loss at all, so its finite-difference gradient is
    zero -- matching what the engine reports.
    """
    np.random.seed(2)
    W = np.random.randn(4, 3)
    mask = np.ones_like(W)
    mask[0, 0] = 0.0
    x = np.random.randn(5, 4)
    labels = np.array([0, 1, 2, 0, 1])

    def loss_from_W(Wmat):
        w = Tensor(Wmat)
        weff = w * Tensor(mask)
        logits = Tensor(x).matmul(weff)
        return float(CrossEntropy()(logits, labels).data)

    tW = Tensor(W.copy(), requires_grad=True)
    weff = tW * Tensor(mask)
    logits = Tensor(x).matmul(weff)
    CrossEntropy()(logits, labels).backward()

    num = numerical_gradient(lambda: loss_from_W(W), W)
    assert max_rel_error(tW.grad, num) < 1e-4
    assert tW.grad[0, 0] == 0.0
    assert abs(num[0, 0]) < 1e-9


def _train_one_neuron(honest: bool, prune_at: int = 20, steps: int = 200):
    """Train a tiny layer, prune one weight midway, track that weight + moments."""
    rng = np.random.RandomState(7)
    layer = Linear(3, 2, rng=rng)
    opt = Adam(layer.parameters(), lr=0.05, honest_masking=honest)
    x = rng.randn(16, 3)
    labels = rng.randint(0, 2, size=16)

    target = (0, 0)  # the connection we will prune
    history = []
    for step in range(steps):
        opt.zero_grad()
        logits = layer(Tensor(x))
        CrossEntropy()(logits, labels).backward()
        opt.step()
        if step == prune_at:
            layer.weight.mask[target] = 0.0
            layer.weight.data = layer.weight.data * layer.weight.mask
        history.append(layer.weight.data[target])
    st = opt.state[id(layer.weight)]
    return np.array(history), st["m"][target], st["v"][target], layer


def test_honest_optimizer_keeps_pruned_weight_zero():
    hist, m, v, _ = _train_one_neuron(honest=True)
    # After pruning, the weight stays exactly zero for the rest of training.
    assert np.allclose(hist[25:], 0.0)
    # And the Adam moments for that connection are frozen at zero.
    assert m == 0.0 and v == 0.0


def test_buggy_optimizer_drifts_pruned_weight():
    """The bug the challenge warns about, made explicit.

    Without honest masking, stale momentum keeps moving the 'pruned' weight, so
    its raw value drifts away from zero after pruning. The model's forward hides
    this (it uses W * mask), but the raw weight -- and any later revival -- is
    corrupted.
    """
    hist, m, v, _ = _train_one_neuron(honest=False)
    drift = np.abs(hist[30:]).max()
    assert drift > 1e-3, f"expected drift, saw {drift:.2e}"


def test_revived_connection_starts_clean():
    """Prune a connection, keep training, then revive it. It must come back
    from zero weight with zero optimizer state -- no stale momentum."""
    rng = np.random.RandomState(11)
    layer = Linear(3, 2, rng=rng)
    opt = Adam(layer.parameters(), lr=0.05, honest_masking=True)
    x = rng.randn(16, 3)
    labels = rng.randint(0, 2, size=16)
    target = (1, 1)

    for step in range(120):
        opt.zero_grad()
        CrossEntropy()(layer(Tensor(x)), labels).backward()
        opt.step()
        if step == 30:
            layer.weight.mask[target] = 0.0
            layer.weight.data = layer.weight.data * layer.weight.mask

    st = opt.state[id(layer.weight)]
    # While masked: weight and moments are all zero.
    assert layer.weight.data[target] == 0.0
    assert st["m"][target] == 0.0 and st["v"][target] == 0.0

    # Revive it.
    layer.weight.mask[target] = 1.0
    # Immediately after revival, before any new gradient, it is still a clean
    # zero-initialised connection with zero optimizer state.
    assert layer.weight.data[target] == 0.0
    assert st["m"][target] == 0.0 and st["v"][target] == 0.0

    # One more step now updates it from a clean slate.
    opt.zero_grad()
    CrossEntropy()(layer(Tensor(x)), labels).backward()
    opt.step()
    # It is allowed to move now (mask is 1 again).
    assert np.isfinite(layer.weight.data[target])
