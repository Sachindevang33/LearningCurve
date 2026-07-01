"""The self-pruning controller.

Ties together an importance criterion (``prune/importance.py``) and a sparsity
schedule (``prune/schedule.py``) to remove connections *during* training under a
hard budget, with optional RigL-style regrowth.

Key behaviours
--------------
* **Global** ranking: connections from every prunable layer are ranked together
  against a single threshold, so layers can end at different sparsities if that
  is what the importance signal wants.
* **Honest masking**: pruning sets the layer mask to 0 *and* zeroes the raw
  weight, so ``W`` (not just ``W * mask``) is genuinely sparse. The mask-aware
  optimizer keeps it that way and zeroes the momentum/variance for pruned
  entries (see optim/optimizers.py).
* **Regrowth (bonus)**: once at the final budget we can, each interval, drop the
  lowest-importance live connections and revive an equal number of dead ones
  with the largest gradient signal. Density stays fixed; a revived connection
  restarts from weight 0 with zero optimizer state, which is exactly why the
  masked-weight bookkeeping has to be correct.
"""

from __future__ import annotations

import numpy as np

from nn import Sequential, Linear
from .importance import ImportanceCriterion
from .schedule import Schedule


class Pruner:
    def __init__(self, model: Sequential, criterion: ImportanceCriterion,
                 schedule: Schedule, frequency: int = 50,
                 regrowth: bool = False, regrow_fraction: float = 0.3):
        try:
            self.layers: list[Linear] = model.linear_layers()
            self.criterion = criterion
            self.schedule = schedule
            self.frequency = max(1, frequency)
            self.regrowth = regrowth
            self.regrow_fraction = regrow_fraction
            self._final = getattr(schedule, "s_f", getattr(schedule, "final_sparsity", 0.0))
        except Exception as exc:
            raise RuntimeError(f"Pruner.__init__ failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Bookkeeping helpers
    # ------------------------------------------------------------------ #
    def total_weights(self) -> int:
        return int(sum(l.weight.data.size for l in self.layers))

    def active_weights(self) -> int:
        return int(sum(l.weight.mask.sum() for l in self.layers))

    def current_sparsity(self) -> float:
        total = self.total_weights()
        return 1.0 - self.active_weights() / total if total else 0.0

    def observe(self) -> None:
        """Forward the current gradients to the criterion (call each step)."""
        self.criterion.observe(self.layers)

    # ------------------------------------------------------------------ #
    # Core actions
    # ------------------------------------------------------------------ #
    def _shapes(self) -> list[tuple]:
        return [l.weight.data.shape for l in self.layers]

    def _apply_flat_mask(self, mask_flat: np.ndarray) -> None:
        """Split a global flat mask back onto layers and enforce honest zeros."""
        offset = 0
        for layer in self.layers:
            n = layer.weight.data.size
            m = mask_flat[offset:offset + n].reshape(layer.weight.data.shape)
            layer.weight.mask = m.astype(np.float64)
            # Honest zero: raw weight is genuinely removed, not just hidden.
            layer.weight.data = layer.weight.data * layer.weight.mask
            offset += n

    def prune_to(self, target_sparsity: float) -> None:
        """Set masks so global sparsity == ``target_sparsity`` (monotonic).

        Uses exact top-k selection (``argpartition``) rather than a value
        threshold, so ties in the score never over- or under-prune the budget.
        """
        try:
            total = self.total_weights()
            k_keep = int(round((1.0 - target_sparsity) * total))
            if k_keep >= total:
                return  # nothing to prune yet
            score_flat = np.concatenate([self.criterion.score(l).ravel() for l in self.layers])
            mask_flat = np.zeros(total, dtype=np.float64)
            if k_keep > 0:
                keep_idx = np.argpartition(score_flat, total - k_keep)[total - k_keep:]
                mask_flat[keep_idx] = 1.0
            self._apply_flat_mask(mask_flat)
        except Exception as exc:
            raise RuntimeError(f"Pruner.prune_to failed: {exc}") from exc

    def regrow(self, fraction: float) -> None:
        """Turn over ``fraction`` of live connections, keeping density fixed.

        Drops the lowest-importance live connections and revives an equal number
        of dead connections with the largest (dense) gradient signal. Exact
        index selection guarantees the active count is preserved even when many
        connections share a tied gradient near convergence.
        """
        try:
            mask_flat = np.concatenate([l.weight.mask.ravel() for l in self.layers]).astype(bool)
            score_flat = np.concatenate([self.criterion.score(l).ravel() for l in self.layers])
            grow_flat = np.concatenate([self.criterion.grow_signal(l).ravel() for l in self.layers])

            live_pos = np.flatnonzero(mask_flat)
            dead_pos = np.flatnonzero(~mask_flat)
            n_drop = int(round(fraction * live_pos.size))
            n_grow = min(n_drop, dead_pos.size)
            if n_drop <= 0 or n_grow <= 0:
                return

            # Exactly n_drop weakest live connections.
            live_scores = score_flat[live_pos]
            drop_idx = live_pos[np.argpartition(live_scores, n_drop)[:n_drop]]
            # Exactly n_grow strongest dead connections.
            dead_grow = grow_flat[dead_pos]
            grow_idx = dead_pos[np.argpartition(dead_grow, dead_pos.size - n_grow)[dead_pos.size - n_grow:]]

            new_mask = mask_flat.copy()
            new_mask[drop_idx] = False
            new_mask[grow_idx] = True
            self._apply_flat_mask(new_mask.astype(np.float64))
        except Exception as exc:
            raise RuntimeError(f"Pruner.regrow failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Called from the training loop
    # ------------------------------------------------------------------ #
    def maybe_prune(self, step: int, total_steps: int) -> bool:
        """Run the schedule; prune (and maybe regrow) on interval boundaries."""
        try:
            if step % self.frequency != 0:
                return False
            target = self.schedule.sparsity_at(step, total_steps)
            self.prune_to(target)
            if self.regrowth and target >= self._final - 1e-9 and self._final > 0:
                self.regrow(self.regrow_fraction)
            return True
        except Exception as exc:
            raise RuntimeError(f"Pruner.maybe_prune failed: {exc}") from exc
