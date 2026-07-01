"""Part 2: train the dense MLP with the from-scratch Adam optimizer.

Reports the learning curve (loss + train/test accuracy over epochs), saves the
raw history and a plot, and asserts training stayed finite (no NaNs).

Run::

    python -m experiments.train_part2
"""

from __future__ import annotations

import os

import numpy as np

from experiments.common import run_training, ensure_results_dir, save_json


class Part2Experiment:
    def run(self) -> dict:
        try:
            results_dir = ensure_results_dir()
            model, _, data, history = run_training(
                sparsity=0.0, seed=0, verbose=True,
            )

            # No-NaN guarantee.
            assert np.all(np.isfinite(history["train_loss"])), "NaN/Inf in loss"

            summary = {
                "final_train_acc": history["train_acc"][-1],
                "final_test_acc": history["test_acc"][-1],
                "final_train_loss": history["train_loss"][-1],
                "epochs": len(history["epoch"]),
                "n_train": int(data.x_train.shape[0]),
                "n_test": int(data.x_test.shape[0]),
                "n_params": int(sum(p.data.size for p in model.parameters())),
            }
            save_json({"history": history, "summary": summary},
                      os.path.join(results_dir, "part2_history.json"))
            self._plot(history, os.path.join(results_dir, "part2_learning_curve.png"))

            print("\nPart 2 summary:", summary)
            return summary
        except Exception as exc:
            raise RuntimeError(f"Part2Experiment.run failed: {exc}") from exc

    @staticmethod
    def _plot(history: dict, path: str) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
            ep = history["epoch"]
            ax1.plot(ep, history["train_loss"], label="train loss", color="C3")
            ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy loss")
            ax1.set_title("Training loss"); ax1.grid(alpha=0.3); ax1.legend()

            ax2.plot(ep, history["train_acc"], label="train acc", color="C0")
            ax2.plot(ep, history["test_acc"], label="test acc", color="C1")
            ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy")
            ax2.set_title("Accuracy"); ax2.grid(alpha=0.3); ax2.legend()

            fig.suptitle("Part 2 - dense MLP on digits (from-scratch Adam)")
            fig.tight_layout()
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print(f"saved learning curve -> {path}")
        except Exception as exc:
            raise RuntimeError(f"Part2Experiment._plot failed: {exc}") from exc


if __name__ == "__main__":
    Part2Experiment().run()
