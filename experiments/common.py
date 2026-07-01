"""Shared experiment configuration and helpers.

Everything the experiments need to be reproducible lives here: fixed
hyper-parameters, seeded model/optimizer construction, and the results
directory. Change one place, change all experiments.
"""

from __future__ import annotations

import json
import os

import numpy as np

from nn import MLP
from optim import Adam
from prune import Pruner, CubicSchedule, ConstantSchedule, build_criterion
from train import load_digits_dataset, Trainer

# --- Fixed experiment configuration -------------------------------------- #
HIDDEN = [64, 128, 64, 10]     # input=64 (8x8 digits), 10 classes
ACTIVATION = "relu"
EPOCHS = 60
BATCH_SIZE = 64
LR = 2e-3
PRUNE_FREQUENCY = 25           # steps between pruning updates
CUBIC_START = 0.15             # begin pruning after 15% of training
CUBIC_END = 0.75               # reach target sparsity by 75%

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def ensure_results_dir() -> str:
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        return RESULTS_DIR
    except Exception as exc:
        raise RuntimeError(f"ensure_results_dir failed: {exc}") from exc


def get_dataset(seed: int = 0):
    """The classification task: sklearn's bundled 8x8 digits (offline)."""
    return load_digits_dataset(test_frac=0.2, seed=seed)


def build_model(data, seed: int) -> MLP:
    try:
        sizes = [data.n_features] + HIDDEN[1:-1] + [data.n_classes]
        return MLP(sizes, activation=ACTIVATION, seed=seed)
    except Exception as exc:
        raise RuntimeError(f"build_model failed: {exc}") from exc


def build_pruner(model, sparsity: float, criterion_name: str, regrowth: bool):
    """Construct a Pruner. sparsity==0 means no pruning (dense baseline)."""
    try:
        if sparsity <= 0.0:
            return None
        schedule = CubicSchedule(
            final_sparsity=sparsity,
            start_frac=CUBIC_START,
            end_frac=CUBIC_END,
        )
        criterion = build_criterion(criterion_name)
        return Pruner(model, criterion, schedule,
                      frequency=PRUNE_FREQUENCY, regrowth=regrowth)
    except Exception as exc:
        raise RuntimeError(f"build_pruner failed: {exc}") from exc


def run_training(sparsity: float, criterion_name: str = "saliency",
                 regrowth: bool = False, seed: int = 0, epochs: int = EPOCHS,
                 verbose: bool = False):
    """Train one model to ``sparsity`` and return (model, pruner, data, history)."""
    try:
        np.random.seed(seed)
        data = get_dataset(seed=seed)
        model = build_model(data, seed=seed)
        opt = Adam(model.parameters(), lr=LR)
        pruner = build_pruner(model, sparsity, criterion_name, regrowth)
        trainer = Trainer(model, opt, pruner, batch_size=BATCH_SIZE, seed=seed)
        history = trainer.fit(data, epochs=epochs, verbose=verbose)
        return model, pruner, data, history
    except Exception as exc:
        raise RuntimeError(f"run_training failed: {exc}") from exc


def save_json(obj, path: str) -> None:
    try:
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2)
    except Exception as exc:
        raise RuntimeError(f"save_json({path}) failed: {exc}") from exc
