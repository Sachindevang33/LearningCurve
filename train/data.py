"""Datasets.

``load_digits_dataset`` uses scikit-learn **only** to fetch the bundled 8x8
handwritten-digits dataset (1797 samples, 64 features, 10 classes). This is the
one sanctioned use of sklearn: loading a standard dataset. No sklearn model,
gradient, or training utility is used anywhere. The dataset ships with sklearn
so a clean clone reproduces numbers with no network access.

``make_spirals`` is a pure-NumPy synthetic dataset used by the fast tests.
"""

from __future__ import annotations

import numpy as np


class Dataset:
    """Container for a train/test split with a seeded mini-batch iterator."""

    def __init__(self, x_train, y_train, x_test, y_test, n_classes: int):
        self.x_train = np.asarray(x_train, dtype=np.float64)
        self.y_train = np.asarray(y_train, dtype=np.int64)
        self.x_test = np.asarray(x_test, dtype=np.float64)
        self.y_test = np.asarray(y_test, dtype=np.int64)
        self.n_classes = n_classes
        self.n_features = self.x_train.shape[1]

    def batches(self, batch_size: int, rng: np.random.RandomState):
        """Yield ``(x, y)`` mini-batches for one shuffled epoch."""
        try:
            n = self.x_train.shape[0]
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                yield self.x_train[idx], self.y_train[idx]
        except Exception as exc:
            raise RuntimeError(f"Dataset.batches failed: {exc}") from exc


def load_digits_dataset(test_frac: float = 0.2, seed: int = 0) -> Dataset:
    """Load sklearn's bundled digits set, standardise features, split."""
    try:
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        data = load_digits()
        x = data.data.astype(np.float64)
        y = data.target.astype(np.int64)
        # Standardise to zero mean / unit variance (stats from full set; the
        # split is only used for evaluation, so this does not leak labels).
        x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=test_frac, random_state=seed, stratify=y
        )
        return Dataset(x_tr, y_tr, x_te, y_te, n_classes=10)
    except Exception as exc:
        raise RuntimeError(f"load_digits_dataset failed: {exc}") from exc


def make_spirals(n_per_class: int = 200, n_classes: int = 3, noise: float = 0.2,
                 test_frac: float = 0.2, seed: int = 0) -> Dataset:
    """Pure-NumPy interleaved spirals (no sklearn)."""
    try:
        rng = np.random.RandomState(seed)
        xs, ys = [], []
        for c in range(n_classes):
            r = np.linspace(0.0, 1.0, n_per_class)
            t = np.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + rng.randn(n_per_class) * noise
            xs.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
            ys.append(np.full(n_per_class, c))
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        perm = rng.permutation(len(y))
        x, y = x[perm], y[perm]
        n_test = int(len(y) * test_frac)
        return Dataset(x[n_test:], y[n_test:], x[:n_test], y[:n_test], n_classes=n_classes)
    except Exception as exc:
        raise RuntimeError(f"make_spirals failed: {exc}") from exc
