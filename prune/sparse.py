"""A genuinely sparse forward path, for honest cost measurement (Part 4).

The dishonest way to "measure" a pruned model's cost is to run the dense
forward pass ``x @ (W * mask)`` and count the zeros as if they were free. They
are not: a dense matmul multiplies by every zero. That number is a lie.

This module builds a CSR-style representation of each layer's *active*
connections and computes the forward pass touching only those. For a layer with
``nnz`` surviving weights and batch ``N`` it performs ``2 * N * nnz``
multiply-adds instead of the dense ``2 * N * fan_in * fan_out``. The output is
numerically identical (up to floating-point summation order) to the dense
masked forward, which we assert in the tests.

Caveat we state openly (see README/DESIGN): in NumPy, this Python-level gather /
scatter is often *slower in wall-clock* than a single vectorised dense BLAS call
at these small sizes, because BLAS is enormously optimised and our scatter has
Python/index overhead. What is genuinely and unavoidably lower is the FLOP
count and the active-parameter memory footprint -- and those are exactly what a
real sparse kernel or sparse-tensor accelerator turns into wall-clock savings.
So we report FLOPs and active params as the honest speedup metric, and we report
wall-clock for both paths transparently rather than cherry-picking.
"""

from __future__ import annotations

import time

import numpy as np

from nn import Linear, Activation, Sequential


class SparseInference:
    """Sparse-aware inference over a trained (pruned) model."""

    def __init__(self, model: Sequential):
        try:
            self.model = model
            self.layers = model.linear_layers()
            # Precompute CSR-ish coordinate lists of active connections.
            self._coords = []
            for layer in self.layers:
                mask = layer.weight.mask.astype(bool)
                rows, cols = np.nonzero(mask)          # active (in, out) pairs
                vals = layer.weight.data[rows, cols]
                self._coords.append((rows, cols, vals, layer.bias.data,
                                     layer.weight.data.shape))
            # Activation modules in graph order (between linears).
            self._acts = [m for m in model.modules if isinstance(m, Activation)]
        except Exception as exc:
            raise RuntimeError(f"SparseInference.__init__ failed: {exc}") from exc

    @staticmethod
    def _apply_activation(kind: str, x: np.ndarray) -> np.ndarray:
        if kind == "relu":
            return np.maximum(0.0, x)
        if kind == "tanh":
            return np.tanh(x)
        if kind == "sigmoid":
            return 1.0 / (1.0 + np.exp(-x))
        return x

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Sparse forward. Only active weights participate in the matmuls."""
        try:
            n = x.shape[0]
            h = x
            for li, (rows, cols, vals, bias, shape) in enumerate(self._coords):
                out = np.zeros((n, shape[1]), dtype=np.float64)
                if rows.size:
                    # products[k] over batch = h[:, in_k] * w_k  -> (N, nnz)
                    prod = h[:, rows] * vals[None, :]
                    # scatter-add each product column into its output neuron.
                    np.add.at(out, (slice(None), cols), prod)
                out = out + bias
                if li < len(self.layers) - 1 and li < len(self._acts):
                    out = self._apply_activation(self._acts[li].kind, out)
                h = out
            return h
        except Exception as exc:
            raise RuntimeError(f"SparseInference.forward failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Cost accounting
    # ------------------------------------------------------------------ #
    def flop_report(self, n: int = 1) -> dict:
        """FLOPs (multiply-adds x2) for dense vs sparse at batch size ``n``."""
        try:
            dense = 0
            sparse = 0
            active = 0
            total = 0
            for rows, cols, vals, bias, shape in self._coords:
                fan_in, fan_out = shape
                dense += 2 * n * fan_in * fan_out
                sparse += 2 * n * int(rows.size)
                active += int(rows.size)
                total += fan_in * fan_out
            return {
                "dense_flops": dense,
                "sparse_flops": sparse,
                "flop_ratio": sparse / dense if dense else 0.0,
                "active_params": active,
                "total_params": total,
                "sparsity": 1.0 - active / total if total else 0.0,
            }
        except Exception as exc:
            raise RuntimeError(f"SparseInference.flop_report failed: {exc}") from exc

    def time_forward(self, x: np.ndarray, repeats: int = 20) -> float:
        """Median wall-clock seconds of the sparse forward over ``repeats``."""
        try:
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                self.forward(x)
                times.append(time.perf_counter() - t0)
            return float(np.median(times))
        except Exception as exc:
            raise RuntimeError(f"SparseInference.time_forward failed: {exc}") from exc


def dense_time_forward(model: Sequential, x: np.ndarray, repeats: int = 20) -> float:
    """Median wall-clock of the ordinary dense masked forward, for comparison."""
    try:
        from engine import Tensor
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(Tensor(x))
            times.append(time.perf_counter() - t0)
        return float(np.median(times))
    except Exception as exc:
        raise RuntimeError(f"dense_time_forward failed: {exc}") from exc
