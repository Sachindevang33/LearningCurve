"""Composite differentiable functions that are cleaner (and more numerically
stable) to implement as a single fused node than as a chain of primitives.

The only member for now is the softmax + cross-entropy loss. Fusing them lets
us use the classic ``softmax - onehot`` gradient, which is both exact and free
of the overflow that a naive ``log(softmax(x))`` chain would suffer.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (pure NumPy helper)."""
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class CrossEntropy:
    """Softmax cross-entropy loss, fused for numerical stability.

    Usage::

        loss = CrossEntropy()(logits, labels)   # scalar Tensor
        loss.backward()

    ``logits`` is a ``(N, C)`` Tensor and ``labels`` is an integer array of
    shape ``(N,)``. The returned Tensor is the mean loss over the batch, and
    its backward writes ``(softmax - onehot) / N`` into ``logits.grad``.
    """

    def __call__(self, logits: Tensor, labels: np.ndarray) -> Tensor:
        try:
            labels = np.asarray(labels).astype(np.int64).reshape(-1)
            z = logits.data
            n, c = z.shape

            probs = softmax(z)
            # log p of the true class, stabilised.
            correct = probs[np.arange(n), labels]
            loss_val = -np.mean(np.log(np.clip(correct, 1e-12, 1.0)))

            out = Tensor(loss_val, _children=(logits,), _op="cross_entropy")

            onehot = np.zeros_like(z)
            onehot[np.arange(n), labels] = 1.0

            def _backward():
                # d loss / d logits = (softmax - onehot) / N, scaled by upstream.
                Tensor._accumulate(logits, (probs - onehot) / n * out.grad)

            out._backward = _backward
            return out
        except Exception as exc:  # pragma: no cover - defensive guard
            raise RuntimeError(f"CrossEntropy forward failed: {exc}") from exc
