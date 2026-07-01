"""Part 1: broadcasting must backpropagate correctly.

The canonical case the challenge calls out is ``(N, D) + (D,)`` -- a bias add.
The gradient w.r.t. the ``(D,)`` bias must be the upstream gradient summed over
the batch axis. We check shapes and values for several broadcasting patterns.
"""

from __future__ import annotations

import numpy as np

from engine import Tensor
from tests._util import numerical_gradient, max_rel_error

TOL = 1e-5


def test_bias_broadcast_shapes_and_values():
    np.random.seed(0)
    x = np.random.randn(8, 5)
    b = np.random.randn(5)
    tx = Tensor(x, requires_grad=True)
    tb = Tensor(b, requires_grad=True)
    loss = (tx + tb).sum()
    loss.backward()

    # Shapes must match the parents exactly.
    assert tx.grad.shape == (8, 5)
    assert tb.grad.shape == (5,)
    # d/db sum(x + b) = number of rows, broadcast over batch.
    assert np.allclose(tb.grad, np.full(5, 8.0))


def test_bias_broadcast_matches_numerical():
    np.random.seed(1)
    x = np.random.randn(6, 4)
    b = np.random.randn(4)
    w = np.random.randn(4, 4)

    def build(tensors):
        tx, tb = tensors
        return ((tx + tb).matmul(Tensor(w))).relu().sum()

    tx = Tensor(x.copy(), requires_grad=True)
    tb = Tensor(b.copy(), requires_grad=True)
    build([tx, tb]).backward()

    def fx():
        return float(build([Tensor(x), Tensor(b)]).data)

    gx = numerical_gradient(fx, x)
    gb = numerical_gradient(fx, b)
    assert max_rel_error(tx.grad, gx) < TOL
    assert max_rel_error(tb.grad, gb) < TOL
    assert tb.grad.shape == (4,)


def test_row_vector_broadcast():
    """(N, D) * (1, D) broadcasting reduces correctly to (1, D)."""
    np.random.seed(2)
    x = np.random.randn(7, 3)
    s = np.random.randn(1, 3)
    tx = Tensor(x, requires_grad=True)
    ts = Tensor(s, requires_grad=True)
    (tx * ts).sum().backward()
    assert ts.grad.shape == (1, 3)
    assert np.allclose(ts.grad, x.sum(axis=0, keepdims=True))


def test_reused_tensor_accumulates():
    """A tensor used twice must receive the summed gradient."""
    np.random.seed(3)
    x = np.random.randn(4, 4)
    tx = Tensor(x, requires_grad=True)
    # f = sum(x + x*x) -> df/dx = 1 + 2x
    (tx + tx * tx).sum().backward()
    assert np.allclose(tx.grad, 1.0 + 2.0 * x)
