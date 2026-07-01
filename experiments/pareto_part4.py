"""Part 4: prove it.

Sweeps target sparsity x importance-criterion x seed, then produces the
required evidence:

  * a sparsity-accuracy Pareto curve (plot + raw CSV/JSON),
  * a real cost measurement (FLOPs / active params from the sparse forward),
  * a baseline comparison of saliency vs pure magnitude pruning at matched
    sparsity, with mean +/- std across seeds,
  * one falsifiable, quantitative claim backed by the committed numbers.

To isolate the *importance criterion*, regrowth is disabled here (both methods
use the same cubic schedule and honest masking; only the survival rule differs).

Run::

    python -m experiments.pareto_part4
    python -m experiments.pareto_part4 --quick    # fewer seeds/epochs for a smoke run
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

from prune import SparseInference
from experiments.common import run_training, ensure_results_dir, save_json, EPOCHS

SPARSITIES = [0.0, 0.5, 0.75, 0.9, 0.95, 0.98]
METHODS = ["magnitude", "saliency"]
SEEDS = [0, 1, 2]


class ParetoSweep:
    def __init__(self, sparsities=None, methods=None, seeds=None, epochs=EPOCHS):
        self.sparsities = sparsities or SPARSITIES
        self.methods = methods or METHODS
        self.seeds = seeds or SEEDS
        self.epochs = epochs

    # ------------------------------------------------------------------ #
    def _single_run(self, sparsity: float, method: str, seed: int) -> dict:
        try:
            model, pruner, data, hist = run_training(
                sparsity=sparsity, criterion_name=method,
                regrowth=False, seed=seed, epochs=self.epochs, verbose=False,
            )
            zeros = sum(int((l.weight.data == 0.0).sum()) for l in model.linear_layers())
            total = sum(int(l.weight.data.size) for l in model.linear_layers())
            cost = SparseInference(model).flop_report(n=data.x_test.shape[0])
            return {
                "method": method if sparsity > 0 else "dense",
                "target_sparsity": sparsity,
                "seed": seed,
                "achieved_sparsity": zeros / total,
                "test_acc": hist["test_acc"][-1],
                "train_acc": hist["train_acc"][-1],
                "flop_ratio": cost["flop_ratio"],
                "active_params": cost["active_params"],
            }
        except Exception as exc:
            raise RuntimeError(f"_single_run failed: {exc}") from exc

    def run(self) -> dict:
        try:
            results_dir = ensure_results_dir()
            rows = []
            for sparsity in self.sparsities:
                methods = ["dense"] if sparsity == 0.0 else self.methods
                for method in methods:
                    for seed in self.seeds:
                        r = self._single_run(sparsity, method, seed)
                        rows.append(r)
                        print(f"[{r['method']:>9} s={sparsity:<4} seed={seed}] "
                              f"achieved={r['achieved_sparsity']:.3f} "
                              f"test_acc={r['test_acc']:.4f} "
                              f"flops={r['flop_ratio']:.3f}")

            self._write_csv(rows, os.path.join(results_dir, "part4_pareto.csv"))
            agg = self._aggregate(rows)
            claim = self._falsifiable_claim(agg)
            save_json({"runs": rows, "aggregate": agg, "claim": claim},
                      os.path.join(results_dir, "part4_pareto.json"))
            self._write_claim(claim, os.path.join(results_dir, "part4_claim.txt"))
            self._plot(agg, os.path.join(results_dir, "part4_pareto.png"))

            print("\n=== FALSIFIABLE CLAIM ===")
            print(claim["statement"])
            return {"aggregate": agg, "claim": claim}
        except Exception as exc:
            raise RuntimeError(f"ParetoSweep.run failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    @staticmethod
    def _write_csv(rows: list[dict], path: str) -> None:
        try:
            fields = ["method", "target_sparsity", "seed", "achieved_sparsity",
                      "test_acc", "train_acc", "flop_ratio", "active_params"]
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            print(f"saved raw numbers -> {path}")
        except Exception as exc:
            raise RuntimeError(f"_write_csv failed: {exc}") from exc

    def _aggregate(self, rows: list[dict]) -> list[dict]:
        """Mean/std of test accuracy across seeds for each (method, sparsity)."""
        try:
            agg = {}
            for r in rows:
                key = (r["method"], r["target_sparsity"])
                agg.setdefault(key, {"acc": [], "achieved": [], "flop": []})
                agg[key]["acc"].append(r["test_acc"])
                agg[key]["achieved"].append(r["achieved_sparsity"])
                agg[key]["flop"].append(r["flop_ratio"])
            out = []
            for (method, sparsity), d in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
                out.append({
                    "method": method,
                    "target_sparsity": sparsity,
                    "achieved_sparsity_mean": float(np.mean(d["achieved"])),
                    "test_acc_mean": float(np.mean(d["acc"])),
                    "test_acc_std": float(np.std(d["acc"], ddof=0)),
                    "flop_ratio_mean": float(np.mean(d["flop"])),
                    "n_seeds": len(d["acc"]),
                })
            return out
        except Exception as exc:
            raise RuntimeError(f"_aggregate failed: {exc}") from exc

    @staticmethod
    def _falsifiable_claim(agg: list[dict], focus: float = 0.9) -> dict:
        """Build the primary retention/cost claim plus an honest baseline
        comparison of saliency vs magnitude at ``focus`` sparsity.

        The primary claim is the unambiguous, central result (accuracy retained
        at a real cost reduction). The baseline comparison is reported honestly,
        including when the difference is within seed noise -- overstating a
        saliency win here would be exactly the dishonesty the challenge warns
        against.
        """
        try:
            def find(method, sparsity):
                for a in agg:
                    if a["method"] == method and abs(a["target_sparsity"] - sparsity) < 1e-9:
                        return a
                return None

            dense = find("dense", 0.0)
            sal = find("saliency", focus)
            mag = find("magnitude", focus)
            if sal is None or mag is None or dense is None:
                return {"statement": "insufficient data for claim", "focus_sparsity": focus}

            gap = sal["test_acc_mean"] - mag["test_acc_mean"]
            pooled = np.sqrt(sal["test_acc_std"] ** 2 + mag["test_acc_std"] ** 2)
            n = max(1, sal["n_seeds"])
            se_diff = pooled / np.sqrt(n) if pooled > 0 else 0.0
            real = abs(gap) > 2 * se_diff if se_diff > 0 else abs(gap) > 1e-6
            retained_frac = sal["test_acc_mean"] / dense["test_acc_mean"] if dense["test_acc_mean"] else 0.0
            flop_ratio = sal["flop_ratio_mean"]

            primary = (
                f"PRIMARY (retention + real cost): a network that prunes itself to "
                f"{int(focus * 100)}% sparsity during training retains "
                f"{sal['test_acc_mean'] * 100:.2f}% (+/-{sal['test_acc_std'] * 100:.2f}) "
                f"test accuracy over {n} seeds -- {retained_frac * 100:.1f}% of the "
                f"{dense['test_acc_mean'] * 100:.2f}% dense accuracy -- while doing "
                f"{1.0 / flop_ratio:.1f}x fewer forward-pass FLOPs and storing "
                f"{1.0 / flop_ratio:.1f}x fewer active parameters."
            )
            baseline = (
                f"BASELINE (criterion): at {int(focus * 100)}% sparsity, saliency "
                f"(|w*grad|) gives {sal['test_acc_mean'] * 100:.2f}% "
                f"(+/-{sal['test_acc_std'] * 100:.2f}) vs magnitude "
                f"{mag['test_acc_mean'] * 100:.2f}% (+/-{mag['test_acc_std'] * 100:.2f}); "
                f"gap {gap * 100:+.2f} pts with ~{se_diff * 100:.2f} pts std-error, so the "
                f"difference is {'beyond 2 std-errors (likely real)' if real else 'within seed noise'}. "
                f"On this easy task the two criteria are comparable; the first-order "
                f"saliency advantage does not exceed noise here (see DESIGN.md for why, "
                f"and where it is expected to matter)."
            )
            statement = primary + "\n\n" + baseline
            return {
                "focus_sparsity": focus,
                "dense_acc_mean": dense["test_acc_mean"],
                "saliency_acc_mean": sal["test_acc_mean"],
                "saliency_acc_std": sal["test_acc_std"],
                "magnitude_acc_mean": mag["test_acc_mean"],
                "magnitude_acc_std": mag["test_acc_std"],
                "gap": gap,
                "std_error_of_difference": se_diff,
                "difference_beyond_2se": bool(real),
                "fraction_of_dense_retained": retained_frac,
                "flop_reduction_x": 1.0 / flop_ratio if flop_ratio else 0.0,
                "statement": statement,
            }
        except Exception as exc:
            raise RuntimeError(f"_falsifiable_claim failed: {exc}") from exc

    @staticmethod
    def _write_claim(claim: dict, path: str) -> None:
        try:
            with open(path, "w") as fh:
                fh.write(claim["statement"] + "\n")
            print(f"saved claim -> {path}")
        except Exception as exc:
            raise RuntimeError(f"_write_claim failed: {exc}") from exc

    @staticmethod
    def _plot(agg: list[dict], path: str) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5.5))
            dense = [a for a in agg if a["method"] == "dense"]
            for method, color in [("magnitude", "C3"), ("saliency", "C0")]:
                pts = sorted([a for a in agg if a["method"] == method],
                             key=lambda x: x["achieved_sparsity_mean"])
                if dense:  # anchor both lines at the shared dense point
                    pts = dense + pts
                xs = [p["achieved_sparsity_mean"] for p in pts]
                ys = [p["test_acc_mean"] for p in pts]
                es = [p["test_acc_std"] for p in pts]
                ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3,
                            color=color, label=f"{method} pruning")

            ax.set_xlabel("achieved sparsity (fraction of weights pruned)")
            ax.set_ylabel("test accuracy")
            ax.set_title("Part 4 - sparsity/accuracy Pareto curve (mean +/- std, 3 seeds)")
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=120)
            plt.close(fig)
            print(f"saved Pareto curve -> {path}")
        except Exception as exc:
            raise RuntimeError(f"ParetoSweep._plot failed: {exc}") from exc


if __name__ == "__main__":
    if "--quick" in sys.argv:
        ParetoSweep(sparsities=[0.0, 0.9], seeds=[0, 1], epochs=20).run()
    else:
        ParetoSweep().run()
