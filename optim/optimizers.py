"""Optimizers implemented from scratch, with correct handling of pruned weights.

The masked-weight problem (the thing most implementations get wrong)
--------------------------------------------------------------------
When a connection is pruned we set its mask entry to 0. Because the forward
pass uses ``W * mask``, the gradient of a pruned weight is exactly 0. People
stop there and assume the weight is now frozen. It is not.

Adam (and SGD-with-momentum) carry *state*. A weight that was active for
thousands of steps has a large first moment ``m``. After pruning, its gradient
is 0, but the update is ``lr * m_hat / (sqrt(v_hat)+eps)`` which is **still
non-zero** because ``m`` and ``v`` decay slowly. So the "pruned" weight keeps
drifting away from zero every step. Two things break:

1. Sparsity becomes a lie. ``W`` is no longer zero, only ``W * mask`` is; if
   you ever measure or export raw weights you are not actually sparse.
2. Regrowth is poisoned. If the connection is later revived (mask 0 -> 1), it
   comes back with a large drifted magnitude and stale momentum, which
   corrupts training.

The correct treatment, maintained as an invariant on every step for any
parameter that carries a mask:

    pruned entry  ==>  weight == 0  AND  m == 0  AND  v == 0

So a pruned weight contributes nothing, accumulates nothing, and a revived
connection restarts cleanly from zero with fresh optimizer state. We derive in
DESIGN.md why "gradient of a masked weight = 0" is the right definition and why
this optimizer bookkeeping is what makes it honest.

``honest_masking=False`` deliberately reproduces the common bug so a test can
demonstrate the difference.
"""

from __future__ import annotations

import numpy as np

from engine import Tensor


class Optimizer:
    """Base optimizer holding a parameter list and per-parameter state."""

    def __init__(self, params: list[Tensor], lr: float, honest_masking: bool = True):
        self.params = list(params)
        self.lr = lr
        self.honest_masking = honest_masking
        self.state: dict[int, dict] = {id(p): {} for p in self.params}

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def _enforce_mask_invariant(self, p: Tensor, st: dict) -> None:
        """Keep pruned entries at zero weight and zero optimizer state."""
        if p.mask is None or not self.honest_masking:
            return
        p.data *= p.mask
        for key in ("m", "v", "momentum"):
            if key in st:
                st[key] *= p.mask


class SGD(Optimizer):
    """SGD with (optional) classical momentum, mask-aware."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9,
                 weight_decay: float = 0.0, honest_masking: bool = True):
        super().__init__(params, lr, honest_masking)
        self.momentum = momentum
        self.weight_decay = weight_decay

    def step(self) -> None:
        try:
            for p in self.params:
                if p.grad is None:
                    continue
                st = self.state[id(p)]
                g = p.grad
                if p.mask is not None and self.honest_masking:
                    g = g * p.mask
                if self.weight_decay:
                    g = g + self.weight_decay * p.data
                buf = st.get("momentum")
                if buf is None:
                    buf = np.zeros_like(p.data)
                buf = self.momentum * buf + g
                st["momentum"] = buf
                p.data -= self.lr * buf
                self._enforce_mask_invariant(p, st)
        except Exception as exc:
            raise RuntimeError(f"SGD.step failed: {exc}") from exc


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015) with decoupled weight decay, mask-aware.

    Parameters
    ----------
    lr, betas, eps:
        Standard Adam hyper-parameters.
    weight_decay:
        Decoupled (AdamW) weight decay. Applied only to live weights.
    honest_masking:
        If ``True`` (default), enforce the pruned-weight invariant above. Set
        ``False`` only to demonstrate the classic momentum-drift bug in tests.
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 honest_masking: bool = True):
        super().__init__(params, lr, honest_masking)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

    def step(self) -> None:
        try:
            self.t += 1
            b1, b2 = self.beta1, self.beta2
            bias1 = 1.0 - b1 ** self.t
            bias2 = 1.0 - b2 ** self.t
            for p in self.params:
                if p.grad is None:
                    continue
                st = self.state[id(p)]
                g = p.grad
                if p.mask is not None and self.honest_masking:
                    # Gradient of a masked weight is 0. Enforce it explicitly so
                    # a stray numerical value can never seed the moments.
                    g = g * p.mask

                m = st.get("m")
                v = st.get("v")
                if m is None:
                    m = np.zeros_like(p.data)
                    v = np.zeros_like(p.data)

                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * (g * g)
                st["m"], st["v"] = m, v

                m_hat = m / bias1
                v_hat = v / bias2
                update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
                p.data -= update

                if self.weight_decay:
                    p.data -= self.lr * self.weight_decay * p.data

                self._enforce_mask_invariant(p, st)
        except Exception as exc:
            raise RuntimeError(f"Adam.step failed: {exc}") from exc
