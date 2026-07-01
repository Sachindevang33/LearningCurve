"""Part 3: train a network that prunes itself to a hard sparsity budget.

Runs the self-pruning training loop (saliency importance + cubic schedule +
honest masking + optional regrowth) to a target sparsity, then reports:
  * the sparsity actually achieved (from the raw weights, not the mask alone),
  * the accuracy cost vs a dense baseline trained identically,
  * the real cost reduction (FLOPs / active params) from the sparse forward.

Run::

    python -m experiments.prune_part3 [target_sparsity] [criterion] [regrowth]
    python -m experiments.prune_part3 0.9 saliency 1
"""

from __future__ import annotations

import os
import sys

import numpy as np

from prune import SparseInference
from experiments.common import run_training, ensure_results_dir, save_json


class Part3Experiment:
    def __init__(self, target_sparsity: float = 0.9,
                 criterion: str = "saliency", regrowth: bool = True):
        self.target = target_sparsity
        self.criterion = criterion
        self.regrowth = regrowth

    def run(self) -> dict:
        try:
            results_dir = ensure_results_dir()

            # Dense reference (same seed / config, no pruning).
            _, _, _, dense_hist = run_training(sparsity=0.0, seed=0, verbose=False)
            dense_acc = dense_hist["test_acc"][-1]

            model, pruner, data, hist = run_training(
                sparsity=self.target, criterion_name=self.criterion,
                regrowth=self.regrowth, seed=0, verbose=True,
            )

            # Honest sparsity: fraction of raw weights that are exactly zero.
            zeros = sum(int((l.weight.data == 0.0).sum()) for l in model.linear_layers())
            total = sum(int(l.weight.data.size) for l in model.linear_layers())
            achieved = zeros / total

            cost = SparseInference(model).flop_report(n=data.x_test.shape[0])

            summary = {
                "target_sparsity": self.target,
                "achieved_sparsity_raw_zeros": achieved,
                "mask_sparsity": pruner.current_sparsity(),
                "criterion": self.criterion,
                "regrowth": self.regrowth,
                "pruned_test_acc": hist["test_acc"][-1],
                "dense_test_acc": dense_acc,
                "accuracy_drop": dense_acc - hist["test_acc"][-1],
                "cost": cost,
            }
            save_json({"history": hist, "summary": summary},
                      os.path.join(results_dir, "part3_summary.json"))
            self._plot(hist, os.path.join(results_dir, "part3_pruning_run.png"))

            print("\nPart 3 summary:")
            for k, v in summary.items():
                print(f"  {k}: {v}")
            return summary
        except Exception as exc:
            raise RuntimeError(f"Part3Experiment.run failed: {exc}") from exc

    @staticmethod
    def _plot(history: dict, path: str) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ep = history["epoch"]
            fig, ax1 = plt.subplots(figsize=(8, 4.5))
            ax1.plot(ep, history["test_acc"], color="C1", label="test acc")
            ax1.plot(ep, history["train_acc"], color="C0", alpha=0.6, label="train acc")
            ax1.set_xlabel("epoch"); ax1.set_ylabel("accuracy")
            ax1.set_ylim(0, 1.02); ax1.grid(alpha=0.3)

            ax2 = ax1.twinx()
            ax2.plot(ep, history["sparsity"], color="C2", ls="--", label="sparsity")
            ax2.set_ylabel("sparsity"); ax2.set_ylim(0, 1.02)

            lines = ax1.get_lines() + ax2.get_lines()
            ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
            ax1.set_title("Part 3 - self-pruning during training")
            fig.tight_layout()
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print(f"saved pruning run plot -> {path}")
        except Exception as exc:
            raise RuntimeError(f"Part3Experiment._plot failed: {exc}") from exc


if __name__ == "__main__":
    target = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
    crit = sys.argv[2] if len(sys.argv) > 2 else "saliency"
    regrow = bool(int(sys.argv[3])) if len(sys.argv) > 3 else True
    Part3Experiment(target, crit, regrow).run()
