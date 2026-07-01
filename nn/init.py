"""Weight initialization.

Why these choices (defended in DESIGN.md):

* **He / Kaiming** for ReLU layers. ReLU zeroes roughly half its inputs, so to
  keep the variance of activations stable across depth we scale the initial
  weights by ``sqrt(2 / fan_in)``. Using Xavier (``1/fan_in``) with ReLU makes
  activations shrink layer over layer and slows training.
* **Xavier / Glorot** for tanh / sigmoid layers, which are (anti)symmetric
  around zero and want ``sqrt(1 / fan_in)`` (or the ``fan_avg`` variant).
* Biases start at zero.

Everything is drawn from a fixed ``np.random.RandomState`` so a given seed
reproduces the exact same initial network, which the Part 4 sweep relies on.
"""

from __future__ import annotations

import numpy as np


class Initializer:
    """Factory of weight-initialization schemes."""

    @staticmethod
    def he(fan_in: int, fan_out: int, rng: np.random.RandomState) -> np.ndarray:
        try:
            std = np.sqrt(2.0 / fan_in)
            return rng.randn(fan_in, fan_out) * std
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"He init failed: {exc}") from exc

    @staticmethod
    def xavier(fan_in: int, fan_out: int, rng: np.random.RandomState) -> np.ndarray:
        try:
            std = np.sqrt(1.0 / fan_in)
            return rng.randn(fan_in, fan_out) * std
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"Xavier init failed: {exc}") from exc

    @classmethod
    def build(cls, kind: str, fan_in: int, fan_out: int, rng: np.random.RandomState) -> np.ndarray:
        try:
            kind = kind.lower()
            if kind == "he":
                return cls.he(fan_in, fan_out, rng)
            if kind == "xavier":
                return cls.xavier(fan_in, fan_out, rng)
            raise ValueError(f"unknown initializer {kind!r}")
        except Exception as exc:
            raise RuntimeError(f"Initializer.build({kind!r}) failed: {exc}") from exc
