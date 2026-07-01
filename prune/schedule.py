"""Sparsity schedules: how fast the target sparsity ramps up during training.

We default to the **cubic** ramp of Zhu & Gupta (2017, "To prune, or not to
prune"). Pruning gradually rather than all at once lets the remaining weights
re-adapt after each removal, and the cubic shape prunes aggressively early
(when the network is over-parameterised and can spare capacity) and gently late
(when every surviving connection matters). One-shot pruning at the end is the
weaker baseline and is provided for comparison.
"""

from __future__ import annotations


class Schedule:
    """Maps training progress to a target sparsity in ``[0, 1)``."""

    def sparsity_at(self, step: int, total_steps: int) -> float:  # pragma: no cover
        raise NotImplementedError


class ConstantSchedule(Schedule):
    """Always report the final sparsity (used for dense 0% runs too)."""

    def __init__(self, final_sparsity: float):
        self.final_sparsity = final_sparsity

    def sparsity_at(self, step: int, total_steps: int) -> float:
        return self.final_sparsity


class CubicSchedule(Schedule):
    """Cubic sparsity ramp.

    ``s(t) = s_f + (s_i - s_f) * (1 - r)**3`` where ``r`` is the fraction of the
    pruning window elapsed. Pruning starts at ``start_frac`` of training and
    reaches ``s_f`` by ``end_frac``, after which sparsity is held constant so the
    network can fine-tune at the final budget.
    """

    def __init__(self, final_sparsity: float, initial_sparsity: float = 0.0,
                 start_frac: float = 0.1, end_frac: float = 0.8):
        try:
            assert 0.0 <= initial_sparsity <= final_sparsity < 1.0
            assert 0.0 <= start_frac < end_frac <= 1.0
            self.s_i = initial_sparsity
            self.s_f = final_sparsity
            self.start_frac = start_frac
            self.end_frac = end_frac
        except Exception as exc:
            raise RuntimeError(f"CubicSchedule.__init__ failed: {exc}") from exc

    def sparsity_at(self, step: int, total_steps: int) -> float:
        try:
            progress = step / max(1, total_steps)
            if progress <= self.start_frac:
                return self.s_i
            if progress >= self.end_frac:
                return self.s_f
            r = (progress - self.start_frac) / (self.end_frac - self.start_frac)
            return self.s_f + (self.s_i - self.s_f) * (1.0 - r) ** 3
        except Exception as exc:
            raise RuntimeError(f"CubicSchedule.sparsity_at failed: {exc}") from exc


class OneShotSchedule(Schedule):
    """Zero sparsity until ``at_frac`` of training, then jump to the target.

    The weaker approach: the network never gets to re-adapt gradually. Kept for
    the ablation in DESIGN.md.
    """

    def __init__(self, final_sparsity: float, at_frac: float = 0.8):
        self.s_f = final_sparsity
        self.at_frac = at_frac

    def sparsity_at(self, step: int, total_steps: int) -> float:
        progress = step / max(1, total_steps)
        return self.s_f if progress >= self.at_frac else 0.0
