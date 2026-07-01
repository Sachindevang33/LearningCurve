"""Mini-batched training loop with optional in-training pruning.

The loop is deliberately explicit so every step of the challenge is visible:

    zero grads -> forward -> loss -> backward -> observe -> optimizer step -> prune

``observe`` updates the importance criterion's running statistics from the
freshly computed gradients; ``maybe_prune`` updates the masks on schedule. The
optimizer runs before pruning so it can enforce the honest-masking invariant on
whatever was pruned last interval.
"""

from __future__ import annotations

import numpy as np

from engine import Tensor, CrossEntropy
from nn import Sequential


class Trainer:
    def __init__(self, model: Sequential, optimizer, pruner=None,
                 batch_size: int = 64, seed: int = 0):
        self.model = model
        self.optimizer = optimizer
        self.pruner = pruner
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)
        self.loss_fn = CrossEntropy()
        self.global_step = 0

    @staticmethod
    def accuracy(model: Sequential, x: np.ndarray, y: np.ndarray) -> float:
        try:
            logits = model(Tensor(x)).data
            return float((logits.argmax(axis=1) == y).mean())
        except Exception as exc:
            raise RuntimeError(f"accuracy failed: {exc}") from exc

    def fit(self, data, epochs: int, verbose: bool = True) -> dict:
        """Train for ``epochs`` and return a history dict of learning curves."""
        try:
            n = data.x_train.shape[0]
            steps_per_epoch = int(np.ceil(n / self.batch_size))
            total_steps = epochs * steps_per_epoch

            history = {
                "epoch": [], "train_loss": [], "train_acc": [],
                "test_acc": [], "sparsity": [],
            }

            for epoch in range(epochs):
                epoch_loss = 0.0
                n_batches = 0
                for xb, yb in data.batches(self.batch_size, self.rng):
                    self.optimizer.zero_grad()
                    logits = self.model(Tensor(xb))
                    loss = self.loss_fn(logits, yb)
                    loss.backward()

                    if self.pruner is not None:
                        self.pruner.observe()
                    self.optimizer.step()
                    if self.pruner is not None:
                        self.pruner.maybe_prune(self.global_step, total_steps)

                    epoch_loss += float(loss.data)
                    n_batches += 1
                    self.global_step += 1

                train_acc = self.accuracy(self.model, data.x_train, data.y_train)
                test_acc = self.accuracy(self.model, data.x_test, data.y_test)
                sparsity = self.pruner.current_sparsity() if self.pruner else 0.0

                history["epoch"].append(epoch)
                history["train_loss"].append(epoch_loss / max(1, n_batches))
                history["train_acc"].append(train_acc)
                history["test_acc"].append(test_acc)
                history["sparsity"].append(sparsity)

                if verbose:
                    print(f"epoch {epoch:3d} | loss {history['train_loss'][-1]:.4f} "
                          f"| train_acc {train_acc:.4f} | test_acc {test_acc:.4f} "
                          f"| sparsity {sparsity:.3f}")

            return history
        except Exception as exc:
            raise RuntimeError(f"Trainer.fit failed: {exc}") from exc
