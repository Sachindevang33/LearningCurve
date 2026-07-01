"""Part 4: real cost measurement (honest).

Trains one model to a target sparsity, then compares the dense masked forward
against the sparse-aware forward on:
  * FLOPs (multiply-adds) -- the honest, hardware-agnostic cost,
  * active parameter count / memory footprint,
  * wall-clock time for both paths (reported transparently).

We state openly that in NumPy the Python-level sparse gather/scatter is often
*slower* in wall-clock than one vectorised dense BLAS call at these sizes; the
genuine, reportable win is the FLOP and active-parameter reduction, which is
what a real sparse kernel turns into latency savings. See DESIGN.md.

Run::

    python -m experiments.cost_benchmark [target_sparsity]
"""

from __future__ import annotations

import os
import sys

import numpy as np

from prune import SparseInference, dense_time_forward
from experiments.common import run_training, ensure_results_dir, save_json


class CostBenchmark:
    def __init__(self, target_sparsity: float = 0.9):
        self.target = target_sparsity

    def run(self) -> dict:
        try:
            results_dir = ensure_results_dir()
            model, _, data, hist = run_training(
                sparsity=self.target, criterion_name="saliency",
                regrowth=True, seed=0, verbose=False,
            )
            x = data.x_test
            sparse = SparseInference(model)

            # Correctness first: sparse forward must equal the dense masked one.
            from engine import Tensor
            dense_logits = model(Tensor(x)).data
            sparse_logits = sparse.forward(x)
            max_diff = float(np.max(np.abs(dense_logits - sparse_logits)))

            flops = sparse.flop_report(n=x.shape[0])
            t_dense = dense_time_forward(model, x, repeats=50)
            t_sparse = sparse.time_forward(x, repeats=50)

            report = {
                "target_sparsity": self.target,
                "test_acc": hist["test_acc"][-1],
                "max_abs_output_diff_dense_vs_sparse": max_diff,
                "flops": flops,
                "wall_clock_dense_s": t_dense,
                "wall_clock_sparse_s": t_sparse,
                "wall_clock_speedup": t_dense / t_sparse if t_sparse else 0.0,
                "note": (
                    "FLOP ratio is the honest speedup a real sparse kernel would "
                    "realise. NumPy wall-clock may favour the dense BLAS path at "
                    "this scale; we report both without cherry-picking."
                ),
            }
            save_json(report, os.path.join(results_dir, "part4_cost.json"))

            print("Cost benchmark:")
            for k, v in report.items():
                print(f"  {k}: {v}")
            return report
        except Exception as exc:
            raise RuntimeError(f"CostBenchmark.run failed: {exc}") from exc


if __name__ == "__main__":
    target = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
    CostBenchmark(target).run()
