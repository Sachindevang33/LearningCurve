"""Composable network layers built on the autodiff engine.

Every layer is a :class:`Module`. Parameters are plain :class:`Tensor`
objects with ``requires_grad=True`` that the module exposes via
:meth:`Module.parameters`.

The pruning mask lives on the :class:`Linear` layer. Crucially, the forward
pass multiplies the weight by its mask **inside the graph**::

    w_eff = weight * mask          # mask is a constant Tensor
    y = x @ w_eff + bias

so a pruned entry (mask 0) contributes a genuine zero to the forward pass and,
because ``d(w * mask)/d w = mask``, automatically receives a zero gradient.
That is the "honest masking" the challenge asks for: the mask is part of the
math, not a cosmetic post-processing step.
"""

from __future__ import annotations

import numpy as np

from engine import Tensor
from .init import Initializer


class Module:
    """Base class: something with parameters that maps Tensors to Tensors."""

    def parameters(self) -> list[Tensor]:
        return []

    def zero_grad(self) -> None:
        try:
            for p in self.parameters():
                p.zero_grad()
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"zero_grad failed: {exc}") from exc

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class Linear(Module):
    """Fully connected layer ``y = x @ (W * mask) + b``.

    Parameters
    ----------
    fan_in, fan_out:
        Input / output feature counts.
    init:
        ``"he"`` (default, for ReLU) or ``"xavier"``.
    rng:
        A seeded ``RandomState`` so initialization is reproducible.
    """

    def __init__(self, fan_in: int, fan_out: int, init: str = "he",
                 rng: np.random.RandomState | None = None):
        try:
            rng = rng if rng is not None else np.random.RandomState(0)
            self.fan_in = fan_in
            self.fan_out = fan_out
            W = Initializer.build(init, fan_in, fan_out, rng)
            self.weight = Tensor(W, requires_grad=True)
            self.bias = Tensor(np.zeros(fan_out), requires_grad=True)
            # The pruning mask (1 = kept, 0 = pruned). Attached to the weight so
            # the optimizer can enforce honest sparsity, and shared by reference
            # with whatever pruner mutates it.
            self.weight.mask = np.ones_like(W)
            # Holds the effective-weight node (W * mask) from the last forward so
            # its gradient (the *dense* gradient, i.e. what the weight would get
            # if it were unmasked) can be read after backward. RigL-style
            # regrowth needs this because a masked weight itself gets zero grad.
            self._w_eff = None
        except Exception as exc:
            raise RuntimeError(f"Linear.__init__ failed: {exc}") from exc

    def forward(self, x: Tensor) -> Tensor:
        try:
            mask_const = Tensor(self.weight.mask)  # constant, no grad
            w_eff = self.weight * mask_const
            self._w_eff = w_eff
            return x.matmul(w_eff) + self.bias
        except Exception as exc:
            raise RuntimeError(f"Linear.forward failed: {exc}") from exc

    def dense_weight_grad(self) -> np.ndarray:
        """Gradient w.r.t. the effective weight from the last backward.

        For live entries this equals ``weight.grad`` (mask == 1); for pruned
        entries it is the gradient the connection *would* receive if it were
        active, which is exactly the signal RigL uses to decide regrowth.
        """
        try:
            if self._w_eff is not None and self._w_eff.grad is not None:
                return self._w_eff.grad
            g = self.weight.grad
            return g if g is not None else np.zeros_like(self.weight.data)
        except Exception as exc:
            raise RuntimeError(f"Linear.dense_weight_grad failed: {exc}") from exc

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class Activation(Module):
    """Wraps a Tensor method (relu/tanh/sigmoid/gelu) as a Module."""

    def __init__(self, kind: str):
        self.kind = kind.lower()

    def forward(self, x: Tensor) -> Tensor:
        try:
            return getattr(x, self.kind)()
        except AttributeError as exc:
            raise ValueError(f"unknown activation {self.kind!r}") from exc


class ReLU(Activation):
    def __init__(self):
        super().__init__("relu")


class Tanh(Activation):
    def __init__(self):
        super().__init__("tanh")


class Sequential(Module):
    """Runs a list of modules in order and collects their parameters."""

    def __init__(self, *modules: Module):
        self.modules = list(modules)

    def forward(self, x: Tensor) -> Tensor:
        try:
            for m in self.modules:
                x = m(x)
            return x
        except Exception as exc:
            raise RuntimeError(f"Sequential.forward failed: {exc}") from exc

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for m in self.modules:
            params.extend(m.parameters())
        return params

    def linear_layers(self) -> list[Linear]:
        """Prunable layers, in order."""
        return [m for m in self.modules if isinstance(m, Linear)]


class MLP(Sequential):
    """A configurable multi-layer perceptron of Linear + activation blocks.

    ``sizes = [64, 128, 64, 10]`` builds ``Linear(64,128) -> act ->
    Linear(128,64) -> act -> Linear(64,10)`` (no activation on the logits).
    """

    def __init__(self, sizes: list[int], activation: str = "relu",
                 seed: int = 0):
        try:
            rng = np.random.RandomState(seed)
            init = "he" if activation == "relu" else "xavier"
            modules: list[Module] = []
            for i in range(len(sizes) - 1):
                modules.append(Linear(sizes[i], sizes[i + 1], init=init, rng=rng))
                if i < len(sizes) - 2:  # no activation after the final layer
                    modules.append(Activation(activation))
            super().__init__(*modules)
            self.sizes = sizes
        except Exception as exc:
            raise RuntimeError(f"MLP.__init__ failed: {exc}") from exc
