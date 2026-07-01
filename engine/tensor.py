"""Reverse-mode automatic differentiation engine.

The engine is built around a single :class:`Tensor` type that wraps a NumPy
array, records the operations that produced it (the computation graph), and
knows how to push a gradient back through that graph with
``backward()``.

Design notes that matter for the AQUA challenge
-----------------------------------------------
* Everything is ``float64``. Gradient checking against finite differences is
  only meaningful at double precision, and the networks here are small enough
  that speed is a non-issue.
* Broadcasting is handled explicitly. Every backward closure reduces the
  upstream gradient back to the shape of the parent with
  :meth:`Tensor._unbroadcast`, so ``(N, D) + (D,)`` differentiates correctly.
* Gradients *accumulate*. A tensor used in several places receives the sum of
  the gradients from each use, which is exactly what reverse mode requires.
* The graph is rebuilt on every forward pass. That is what lets the same code
  stay correct when a pruning mask changes the effective weights between
  steps: nothing about the topology is cached across steps.
"""

from __future__ import annotations

import numpy as np


class Tensor:
    """A node in a reverse-mode autodiff graph.

    Parameters
    ----------
    data:
        Array-like payload. Stored as a contiguous ``float64`` NumPy array.
    requires_grad:
        If ``True`` this tensor participates in gradient accumulation. Leaf
        parameters (weights, biases) set this; constants (a pruning mask, a
        one-hot target) leave it ``False``.
    _children:
        The tensors this one was directly computed from. Only the engine sets
        this; users never pass it.
    _op:
        A short label used for debugging / graph inspection.
    """

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op", "mask")

    def __init__(self, data, requires_grad: bool = False, _children: tuple = (), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.requires_grad = requires_grad
        # No-op backward for leaves / constants.
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        # Optional pruning mask attached by a Linear layer. The optimizer reads
        # it to keep pruned weights honest (see optim/optimizers.py). It is a
        # plain NumPy array, never a differentiable Tensor.
        self.mask = None

    # ------------------------------------------------------------------ #
    # Basic properties
    # ------------------------------------------------------------------ #
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def T(self):
        return self.transpose()

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad}, op={self._op!r})"

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _ensure_tensor(x) -> "Tensor":
        """Wrap scalars / arrays into a (constant) Tensor if needed."""
        return x if isinstance(x, Tensor) else Tensor(x)

    @staticmethod
    def _accumulate(t: "Tensor", g: np.ndarray) -> None:
        """Add ``g`` into ``t.grad`` (reverse mode gradient accumulation)."""
        if t.grad is None:
            t.grad = g.copy()
        else:
            t.grad = t.grad + g

    @staticmethod
    def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
        """Reduce ``grad`` back down to ``shape``.

        NumPy broadcasting turns a ``shape`` array into something larger during
        the forward pass; the adjoint of broadcasting is a sum over exactly the
        axes that were expanded. This is the single most common place a hand
        written engine goes wrong, so it lives in one audited helper.
        """
        # 1) Collapse any leading axes that broadcasting added.
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        # 2) Sum over axes that were size-1 in the original and got stretched.
        for axis, dim in enumerate(shape):
            if dim == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)
        return grad.reshape(shape)

    def zero_grad(self) -> None:
        self.grad = None

    def detach(self) -> "Tensor":
        """Return a constant copy that is disconnected from the graph."""
        return Tensor(self.data.copy(), requires_grad=False)

    # ------------------------------------------------------------------ #
    # Element-wise binary ops (with broadcasting)
    # ------------------------------------------------------------------ #
    def __add__(self, other) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(self.data + other.data, _children=(self, other), _op="add")

        def _backward():
            Tensor._accumulate(self, Tensor._unbroadcast(out.grad, self.shape))
            Tensor._accumulate(other, Tensor._unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(self.data * other.data, _children=(self, other), _op="mul")

        def _backward():
            Tensor._accumulate(self, Tensor._unbroadcast(out.grad * other.data, self.shape))
            Tensor._accumulate(other, Tensor._unbroadcast(out.grad * self.data, other.shape))

        out._backward = _backward
        return out

    def __sub__(self, other) -> "Tensor":
        return self + (-self._ensure_tensor(other))

    def __truediv__(self, other) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(self.data / other.data, _children=(self, other), _op="div")

        def _backward():
            Tensor._accumulate(self, Tensor._unbroadcast(out.grad / other.data, self.shape))
            Tensor._accumulate(
                other,
                Tensor._unbroadcast(-out.grad * self.data / (other.data ** 2), other.shape),
            )

        out._backward = _backward
        return out

    def __neg__(self) -> "Tensor":
        out = Tensor(-self.data, _children=(self,), _op="neg")

        def _backward():
            Tensor._accumulate(self, -out.grad)

        out._backward = _backward
        return out

    def __pow__(self, power: float) -> "Tensor":
        assert isinstance(power, (int, float)), "only constant powers are supported"
        out = Tensor(self.data ** power, _children=(self,), _op=f"pow{power}")

        def _backward():
            Tensor._accumulate(self, out.grad * power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    # Reflected ops so ``2 * t`` and ``1 - t`` etc. work.
    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return self._ensure_tensor(other) + (-self)

    def __rtruediv__(self, other):
        return self._ensure_tensor(other) / self

    # ------------------------------------------------------------------ #
    # Matmul
    # ------------------------------------------------------------------ #
    def matmul(self, other) -> "Tensor":
        other = self._ensure_tensor(other)
        out = Tensor(self.data @ other.data, _children=(self, other), _op="matmul")

        def _backward():
            # d/dA (A@B) = grad @ B^T ; d/dB (A@B) = A^T @ grad
            Tensor._accumulate(self, out.grad @ other.data.T)
            Tensor._accumulate(other, self.data.T @ out.grad)

        out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    def transpose(self) -> "Tensor":
        out = Tensor(self.data.T, _children=(self,), _op="transpose")

        def _backward():
            Tensor._accumulate(self, out.grad.T)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Reductions
    # ------------------------------------------------------------------ #
    def sum(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _children=(self,), _op="sum")

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            Tensor._accumulate(self, np.ones_like(self.data) * grad)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> "Tensor":
        out = Tensor(self.data.mean(axis=axis, keepdims=keepdims), _children=(self,), _op="mean")
        count = self.data.size if axis is None else self.data.shape[axis]

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            Tensor._accumulate(self, np.ones_like(self.data) * grad / count)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Unary math
    # ------------------------------------------------------------------ #
    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        out = Tensor(e, _children=(self,), _op="exp")

        def _backward():
            Tensor._accumulate(self, out.grad * e)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = Tensor(np.log(self.data), _children=(self,), _op="log")

        def _backward():
            Tensor._accumulate(self, out.grad / self.data)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Non-linearities
    # ------------------------------------------------------------------ #
    def relu(self) -> "Tensor":
        out = Tensor(np.maximum(0.0, self.data), _children=(self,), _op="relu")

        def _backward():
            Tensor._accumulate(self, out.grad * (self.data > 0.0))

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, _children=(self,), _op="tanh")

        def _backward():
            Tensor._accumulate(self, out.grad * (1.0 - t * t))

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(s, _children=(self,), _op="sigmoid")

        def _backward():
            Tensor._accumulate(self, out.grad * s * (1.0 - s))

        out._backward = _backward
        return out

    def gelu(self) -> "Tensor":
        """GELU via the tanh approximation (Hendrycks & Gimpel, 2016)."""
        x = self.data
        c = np.sqrt(2.0 / np.pi)
        inner = c * (x + 0.044715 * x ** 3)
        t = np.tanh(inner)
        out_data = 0.5 * x * (1.0 + t)
        out = Tensor(out_data, _children=(self,), _op="gelu")

        def _backward():
            dinner = c * (1.0 + 3.0 * 0.044715 * x ** 2)
            sech2 = 1.0 - t * t
            dx = 0.5 * (1.0 + t) + 0.5 * x * sech2 * dinner
            Tensor._accumulate(self, out.grad * dx)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # The backward pass
    # ------------------------------------------------------------------ #
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Reverse-mode differentiation from this tensor.

        Builds a reverse topological order of the graph rooted here, seeds this
        node's gradient (defaults to ones, so a scalar loss gives d loss/d x),
        then invokes each node's local backward closure exactly once. Because
        every closure *accumulates* into its parents, a parameter reused in
        several sub-expressions ends up with the correct summed gradient.
        """
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: "Tensor"):
            if id(node) in visited:
                return
            visited.add(id(node))
            for child in node._prev:
                build(child)
            topo.append(node)

        build(self)

        if grad is None:
            grad = np.ones_like(self.data)
        self.grad = np.asarray(grad, dtype=np.float64)

        for node in reversed(topo):
            node._backward()
