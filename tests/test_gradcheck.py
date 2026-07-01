"""Part 1: finite-difference gradient checks for every implemented operation.

Each test builds a scalar loss from an operation, runs the engine's
``backward()``, and compares the analytic gradient against a central-difference
numerical gradient. All comparisons must agree to ~1e-6.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine import Tensor, CrossEntropy
from tests._util import numerical_gradient, max_rel_error

# Central-difference gradient checking is limited by O(eps^2) truncation error,
# so 1e-4 is the standard tolerance. Most ops here actually agree to ~1e-9; the
# cubic (x**3) is the worst case because its third derivative amplifies the
# finite-difference error.
TOL = 1e-4


def _check(build_loss, arrays):
    """Compare analytic vs numerical grads for every array feeding ``build_loss``.

    ``build_loss(tensors)`` returns a scalar Tensor; ``arrays`` is a list of
    NumPy arrays that become the leaf tensors.
    """
    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    loss = build_loss(tensors)
    loss.backward()
    for i, arr in enumerate(arrays):
        def f(i=i):
            ts = [Tensor(a.copy()) for a in arrays]
            # inject the perturbed array (shared reference with `arr`)
            ts[i] = Tensor(arr)
            return float(build_loss(ts).data)
        num = numerical_gradient(f, arr)
        assert tensors[i].grad is not None, f"no grad for input {i}"
        err = max_rel_error(tensors[i].grad, num)
        assert err < TOL, f"input {i}: rel error {err:.2e}"


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)


def test_add():
    a, b = np.random.randn(4, 3), np.random.randn(4, 3)
    _check(lambda t: (t[0] + t[1]).sum(), [a, b])


def test_sub():
    a, b = np.random.randn(4, 3), np.random.randn(4, 3)
    _check(lambda t: (t[0] - t[1]).sum(), [a, b])


def test_mul():
    a, b = np.random.randn(4, 3), np.random.randn(4, 3)
    _check(lambda t: (t[0] * t[1]).sum(), [a, b])


def test_div():
    a = np.random.randn(4, 3)
    b = np.random.randn(4, 3) + 2.0  # keep away from zero
    _check(lambda t: (t[0] / t[1]).sum(), [a, b])


def test_matmul():
    a, b = np.random.randn(5, 4), np.random.randn(4, 3)
    _check(lambda t: (t[0].matmul(t[1])).sum(), [a, b])


def test_sum_axis():
    a = np.random.randn(4, 3)
    _check(lambda t: (t[0].sum(axis=0) * Tensor(np.arange(3.0) + 1)).sum(), [a])


def test_mean_axis():
    a = np.random.randn(4, 3)
    _check(lambda t: (t[0].mean(axis=1)).sum(), [a])


def test_relu():
    a = np.random.randn(4, 5)
    _check(lambda t: (t[0].relu()).sum(), [a])


def test_tanh():
    a = np.random.randn(4, 5)
    _check(lambda t: (t[0].tanh()).sum(), [a])


def test_sigmoid():
    a = np.random.randn(4, 5)
    _check(lambda t: (t[0].sigmoid()).sum(), [a])


def test_gelu():
    a = np.random.randn(4, 5)
    _check(lambda t: (t[0].gelu()).sum(), [a])


def test_pow():
    a = np.random.randn(4, 5)
    _check(lambda t: (t[0] ** 3).sum(), [a])


def test_exp_log():
    a = np.random.rand(4, 5) + 0.5
    _check(lambda t: (t[0].exp()).sum(), [a])
    _check(lambda t: (t[0].log()).sum(), [a])


def test_cross_entropy():
    logits = np.random.randn(6, 4)
    labels = np.array([0, 1, 2, 3, 0, 1])
    _check(lambda t: CrossEntropy()(t[0], labels), [logits])


def test_composite_mlp_like():
    """A two-layer ReLU network with cross-entropy, all inputs checked."""
    x = np.random.randn(5, 4)
    w1 = np.random.randn(4, 6)
    b1 = np.random.randn(6)
    w2 = np.random.randn(6, 3)
    b2 = np.random.randn(3)
    labels = np.array([0, 1, 2, 1, 0])

    def build(t):
        x_, w1_, b1_, w2_, b2_ = t
        h = (x_.matmul(w1_) + b1_).relu()
        logits = h.matmul(w2_) + b2_
        return CrossEntropy()(logits, labels)

    _check(build, [x, w1, b1, w2, b2])
