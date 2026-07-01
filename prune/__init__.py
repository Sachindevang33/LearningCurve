"""Self-pruning: importance criteria, schedules, and the pruning controller (Part 3)."""

from .importance import (
    ImportanceCriterion, MagnitudeImportance, SaliencyImportance, build_criterion,
)
from .schedule import Schedule, ConstantSchedule, CubicSchedule, OneShotSchedule
from .pruner import Pruner
from .sparse import SparseInference, dense_time_forward

__all__ = [
    "ImportanceCriterion", "MagnitudeImportance", "SaliencyImportance",
    "build_criterion", "Schedule", "ConstantSchedule", "CubicSchedule",
    "OneShotSchedule", "Pruner", "SparseInference", "dense_time_forward",
]
