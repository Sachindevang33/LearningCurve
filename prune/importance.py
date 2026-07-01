"""Importance criteria: how a connection earns the right to survive.

Two criteria are implemented:

``MagnitudeImportance``
    ``score = |W|``. The trivial baseline. Justification: an L2-regularised
    optimum makes weight magnitude a rough proxy for usefulness, but it ignores
    the loss landscape entirely.

``SaliencyImportance`` (our main criterion)
    ``score = |W * g_bar|`` where ``g_bar`` is a running (EMA) estimate of the
    loss gradient w.r.t. the weight. This is a first-order Taylor estimate of
    the increase in loss from removing the connection. Derivation:

        Removing connection i sends ``w_i -> 0``, i.e. ``dw_i = -w_i``.
        First-order Taylor of the loss:  ``dL ≈ (dL/dw_i) * dw_i = -g_i w_i``.
        So the loss *increase* if removed is ``|dL| ≈ |g_i w_i|``.

    A single mini-batch gradient is noisy, so we smooth ``g_i`` with an EMA over
    recent steps, which approximates the full-batch gradient ``E[g_i]``. See
    DESIGN.md for why the second-order (Hessian) term is dropped and when that
    approximation is worst.
"""

from __future__ import annotations

import numpy as np

from nn import Linear


class ImportanceCriterion:
    """Base class. ``observe`` accumulates any per-step statistics it needs;
    ``score`` returns a per-weight importance array for one layer."""

    name = "base"

    def observe(self, layers: list[Linear]) -> None:
        """Called each optimizer step, after gradients are populated."""
        return None

    def score(self, layer: Linear) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def grow_signal(self, layer: Linear) -> np.ndarray:
        """Signal used to pick which dead connections to regrow.

        RigL grows the connections with the largest gradient magnitude, since a
        large gradient on a currently-zero weight means the loss would drop most
        if that connection came back. We use the *dense* gradient because a
        masked weight's own gradient is (correctly) zero.
        """
        return np.abs(layer.dense_weight_grad())


class MagnitudeImportance(ImportanceCriterion):
    name = "magnitude"

    def score(self, layer: Linear) -> np.ndarray:
        try:
            return np.abs(layer.weight.data)
        except Exception as exc:
            raise RuntimeError(f"MagnitudeImportance.score failed: {exc}") from exc


class SaliencyImportance(ImportanceCriterion):
    """|W * EMA(grad)| — a first-order Taylor saliency estimate."""

    name = "saliency"

    def __init__(self, beta: float = 0.9):
        self.beta = beta
        self._grad_ema: dict[int, np.ndarray] = {}

    def observe(self, layers: list[Linear]) -> None:
        try:
            for layer in layers:
                # Track the EMA of the *dense* gradient so the same statistic
                # scores live connections (|w * g|) and drives regrowth of dead
                # ones (|g| on currently-zero weights).
                g = layer.dense_weight_grad()
                key = id(layer)
                prev = self._grad_ema.get(key)
                if prev is None:
                    self._grad_ema[key] = g.copy()
                else:
                    self._grad_ema[key] = self.beta * prev + (1.0 - self.beta) * g
        except Exception as exc:
            raise RuntimeError(f"SaliencyImportance.observe failed: {exc}") from exc

    def score(self, layer: Linear) -> np.ndarray:
        try:
            g_bar = self._grad_ema.get(id(layer))
            if g_bar is None:
                # Fall back to magnitude before any gradient has been seen.
                return np.abs(layer.weight.data)
            return np.abs(layer.weight.data * g_bar)
        except Exception as exc:
            raise RuntimeError(f"SaliencyImportance.score failed: {exc}") from exc

    def grow_signal(self, layer: Linear) -> np.ndarray:
        # Use the smoothed gradient magnitude for a less noisy regrow decision.
        g_bar = self._grad_ema.get(id(layer))
        if g_bar is None:
            return super().grow_signal(layer)
        return np.abs(g_bar)


def build_criterion(name: str) -> ImportanceCriterion:
    try:
        name = name.lower()
        if name == "magnitude":
            return MagnitudeImportance()
        if name == "saliency":
            return SaliencyImportance()
        raise ValueError(f"unknown importance criterion {name!r}")
    except Exception as exc:
        raise RuntimeError(f"build_criterion({name!r}) failed: {exc}") from exc
