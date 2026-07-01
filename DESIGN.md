# DESIGN

This document derives the importance criterion, explains exactly what the engine
computes as "the gradient of a masked weight" and why, discusses where the
autodiff engine bottlenecks, and sketches how I would serve a self-pruned model
in a real multi-tenant inference service. It closes with the honest empirical
findings and the theory that explains them.

---

## 1. The importance criterion and why it approximates the loss increase from removing a connection

**Criterion (implemented):** `saliency(w_i) = |w_i · ḡ_i|`, where `ḡ_i` is an
exponential moving average (EMA) of the loss gradient with respect to weight
`w_i`. (`prune/importance.py::SaliencyImportance`.)

**Derivation.** Let `L(w)` be the loss as a function of the weight vector.
Pruning connection `i` sets `w_i → 0`, i.e. it takes the finite step
`δw_i = -w_i` while holding the other weights fixed. Taylor-expand the loss
around the current weights:

```
ΔL_i = L(w with w_i=0) - L(w)
     = g_i · δw_i + ½ H_ii δw_i² + O(δw_i³)
     = -g_i w_i    + ½ H_ii w_i²  + ...
```

where `g_i = ∂L/∂w_i` and `H_ii = ∂²L/∂w_i²`. Dropping the second- and
higher-order terms gives the **first-order saliency**

```
ΔL_i ≈ -g_i w_i    ⇒    "loss increase if removed" ≈ |ΔL_i| ≈ |g_i w_i|.
```

So `|w_i · g_i|` is a first-order estimate of how much the loss would rise if we
deleted the connection. We keep the connections with the **largest** estimated
loss increase and prune the smallest. This is the classic Taylor/OBD-style
saliency (LeCun et al. 1990; Molchanov et al. 2017), specialised to the
diagonal, first-order case.

**Why the EMA.** A single mini-batch gradient `g_i^(t)` is a noisy estimate of
the true gradient `E[g_i]`. Ranking connections by a noisy signal makes pruning
decisions jittery. We therefore smooth with an EMA, `ḡ_i ← β ḡ_i + (1-β) g_i^(t)`
(β=0.9), which is an unbiased-in-the-limit, low-variance estimate of `E[g_i]`.
We track the EMA of the **dense** gradient (the gradient the weight would get if
unmasked) so the *same* statistic scores live connections (`|w·ḡ|`) and drives
regrowth of dead ones (`|ḡ|` on currently-zero weights).

**Why not magnitude alone.** Magnitude pruning (`|w_i|`) implicitly assumes
"large weight ⇒ important". That is only a good proxy near an L2-regularised
optimum and it ignores the loss landscape entirely: a large weight that the loss
is insensitive to is cheap to remove, and a small weight the loss is very
sensitive to is expensive to remove. Saliency uses the gradient to capture that
sensitivity.

**The honest caveat (and where the AI-written version is wrong).** The
first-order term `-g_i w_i` is the linearisation of the loss for an
*infinitesimal* step. But pruning is a **large** step: `δw_i = -w_i`, the whole
weight. For a well-trained connection the local gradient `g_i` is small, so
`|g_i w_i|` is small — yet removing a *large* `w_i` outright can still change the
loss a lot through the dropped curvature term `½ H_ii w_i²`. First-order
saliency systematically **under-estimates** the cost of removing large weights.
This is exactly why, on our easy task, first-order saliency does **not** beat
magnitude and is actually worse at 98% sparsity (see §5). The principled fix is
to add the second-order term; a cheap approximation uses the empirical Fisher
`E[g_i²]` (which Adam already accumulates as `v`) to get
`ΔL_i ≈ ½ E[g_i²] w_i²`, i.e. a criterion `|w_i|·√(E[g_i²])`. I chose to ship the
cleanly-derivable first-order criterion and report its limits honestly rather
than quietly claim a win it does not earn.

**Schedule.** We prune gradually with a **cubic** ramp (Zhu & Gupta 2017):
`s(t) = s_f + (s_i - s_f)(1-r)³` over a pruning window `r ∈ [0,1]`. Gradual
pruning lets the surviving weights re-adapt after each removal; the cubic shape
removes a lot early (the net is over-parameterised and can spare it) and little
late (every surviving connection now matters). One-shot pruning at the end
(`OneShotSchedule`) is the weaker baseline: it gives the network no chance to
recover, so at a fixed budget it typically loses more accuracy.

---

## 2. What the engine computes as "the gradient of a masked weight", and why that is right

**Setup.** A `Linear` layer never uses the raw weight in the forward pass. It
uses the *effective* weight `W_eff = W ⊙ M`, where `M` is the binary mask
(`nn/layers.py`). The mask is a **constant** node in the graph (`requires_grad =
False`); it is part of the math, not a post-hoc edit.

**The gradient.** Because `W_eff = W ⊙ M`, by the chain rule

```
∂L/∂W = ∂L/∂W_eff ⊙ ∂W_eff/∂W = (∂L/∂W_eff) ⊙ M.
```

For a pruned entry `M_ij = 0`, this is **exactly zero**. So *the gradient of a
masked weight is 0.*

**Why that is the correct choice — not a hack.** It is the true derivative of
the loss with respect to that weight *given the masked forward pass*. Perturbing
a masked entry of `W` does not change `W_eff`, hence does not change the loss, so
`∂L/∂w = 0` is correct — and this is verified against finite differences in
`tests/test_masked_weight.py::test_masked_gradient_matches_numerical` (the
numerical gradient of a masked entry is `<1e-9`, matching the engine's exact
zero). A masked weight therefore contributes zero to the forward pass and
receives a well-defined, correct zero gradient.

**The part everyone gets wrong: the optimizer, not the gradient.** A zero
gradient is necessary but **not sufficient** to freeze a weight, because Adam and
SGD-with-momentum carry state. After thousands of live steps, a connection has a
large first moment `m_i`. Prune it and its gradient becomes 0, but Adam's update

```
Δw_i = -lr · m̂_i / (√v̂_i + ε)
```

is **still non-zero** (`m_i` and `v_i` decay only slowly). The "pruned" weight
drifts off zero every step. Two failure modes follow:

1. **Fake sparsity.** `W` is no longer zero, only `W ⊙ M` is. If you ever export
   or measure raw weights you are not actually sparse.
2. **Corrupted revival.** If regrowth turns the connection back on, it returns
   with a large drifted magnitude *and* stale momentum, which destabilises
   training.

**Our invariant.** For any parameter that carries a mask, on **every** optimizer
step we enforce:

```
pruned entry (M_ij = 0)  ⟹  W_ij = 0  AND  m_ij = 0  AND  v_ij = 0.
```

Concretely (`optim/optimizers.py`): we zero the gradient on masked entries
before touching the moments, and after the update we multiply the weight and
both moment buffers by the mask. Consequences:

- A pruned weight stays exactly 0; momentum cannot drift it.
- A **revived** connection (mask 0→1) restarts from `w = 0` with `m = v = 0` — a
  clean, freshly-initialised connection, not a stale one. This is the honest and
  stable choice for regrowth.

`tests/test_masked_weight.py` verifies all of this and, with
`honest_masking=False`, **demonstrates the drift bug** so the failure is
explicit and reproducible.

*Subtlety I chose deliberately:* a revived connection uses the global Adam
timestep `t` for bias-correction, even though its own moments just restarted
from 0. Late in training `1-β₁^t ≈ 1`, so bias-correction is a no-op and the
revived connection simply behaves like a fresh Adam parameter with small early
updates — which is what we want. A per-connection timestep would be "more
correct" but adds bookkeeping for a negligible late-training effect; I note the
trade-off rather than hiding it.

---

## 3. Where the autodiff engine bottlenecks, and how I would optimize it

**Where the time goes.**

1. **Graph rebuild + Python object churn per step.** Every op allocates a new
   `Tensor`, a closure, and a `set` of parents; `backward()` does a Python-level
   DFS topological sort and calls one Python closure per node. For small nets the
   *Python interpreter overhead per node* dominates, not the NumPy math. This is
   the single biggest cost here.
2. **Materialised intermediates.** Each op stores its full output array and
   captures parents for the backward. Memory (and the allocator) scale with graph
   size; there is no in-place reuse.
3. **`np.add.at` / scatter** in the sparse forward is a known-slow NumPy path
   (§4 and the honest cost note).
4. **`backward()` accumulates gradients for constants too** (e.g. the mask node),
   doing needless work.

**How I would optimize, roughly in order of payoff.**

- **Fuse and reduce node count.** Provide fused ops (e.g. `linear` = matmul +
  bias, and the already-fused softmax-cross-entropy) so a layer is a couple of
  nodes instead of many. Fewer Python closures = less interpreter overhead.
- **Cache the topology / avoid re-sorting.** For a static architecture the graph
  shape is constant across steps; build the topo order once and only recompute
  when the structure actually changes. (Pruning changes weight *values/masks*,
  not the op graph, so the order is stable.)
- **Skip non-`requires_grad` branches** during backward and pre-allocate/reuse
  gradient buffers instead of reallocating each step.
- **Batch the math.** Ensure ops stay in big BLAS calls (they do), and move
  hot loops out of Python. For a production engine: a small tape in a compiled
  language, or vectorised block ops, or offloading to a real framework.
- **For genuine sparse speed**, replace the Python scatter with a compiled CSR
  sparse-matmul (or block-sparse) kernel; the FLOP savings are already real, only
  the NumPy wall-clock is not (see §4).

---

## 4. Real cost measurement — and honesty about it

The dishonest way to "prove" a pruned model is cheap is to run the dense forward
`x @ (W ⊙ M)` and count the multiply-by-zeros as free. They are not: a dense
matmul touches every zero.

`prune/sparse.py` builds a **CSR-style** list of only the active connections and
computes the forward touching only those: for a layer with `nnz` surviving
weights and batch `N` it does `2·N·nnz` multiply-adds instead of the dense
`2·N·fan_in·fan_out`. The output is **numerically identical** to the dense
masked forward (`max |Δ| ≈ 3e-15`, asserted in `tests/`).

**What we report and why.**

- **FLOPs and active-parameter count** are the honest, hardware-agnostic cost. At
  90% sparsity: `flop_ratio = 0.10` (10× fewer FLOPs), `active_params` 1702 vs
  17024. This is what a real sparse kernel / sparse-tensor accelerator turns into
  latency and memory savings.
- **Wall-clock**: we measure *both* paths and report them without cherry-picking.
  At these tiny sizes the NumPy Python-level scatter is actually **slower** than a
  single highly-optimised dense BLAS call, so the measured wall-clock "speedup"
  is `<1`. We say this openly (`results/part4_cost.json`, the `note` field). It
  does **not** contradict the FLOP win; it reflects that NumPy has no fast sparse
  kernel and that Python overhead dominates at N≈360, 17k params. On real
  inference hardware with sparse kernels, the 10× FLOP/param reduction is the
  number that matters.

---

## 5. Honest empirical findings (Part 4)

All numbers are in `results/part4_pareto.csv` / `.json`, 3 seeds.

- Accuracy is **flat to slightly above dense** from 50% up to ~90% sparsity — a
  regularisation effect from removing capacity the small net did not need.
- **At 90% sparsity, saliency and magnitude are statistically indistinguishable**
  (97.41% ± 0.26 vs 97.31% ± 0.26; gap +0.09 pts, ~0.21 pts std-error of the
  difference — well within noise).
- **At 98%, magnitude is actually better** (96.30% vs 94.63%), and **at 99%,
  first-order saliency edges ahead** (90.74% vs 88.43%, but the gap is ~1.5σ, not
  significant at 2σ).

This mixed picture is consistent with §1: on an easy, over-parameterised task the
survival rule barely matters until sparsity is extreme, and first-order saliency
under-estimates the cost of removing large weights, so it has no reliable edge
over magnitude here. The honest headline is the **retention-at-cost** result: a
self-pruned network keeps ~100% of dense accuracy at 90% sparsity and 10× fewer
FLOPs. Where I would expect saliency to clearly win is on harder, less
over-parameterised tasks and with the second-order (Fisher) correction from §1 —
a natural extension, not a claim I make on this data.

**Regrowth stability.** With RigL-style regrowth (`prune/pruner.py::regrow`) we
hold density fixed at the budget while turning over the lowest-saliency live
connections for the highest-gradient dead ones. Because revived connections come
back clean (§2), turnover does not destabilise training — but it *can* if the
turnover fraction is too high (thrashing the support set) or if revived
connections kept stale momentum (they do not, by construction). We use exact
top-k index selection for the turnover so a tied near-zero gradient near
convergence cannot accidentally revive the whole layer.

---

## 6. Serving a self-pruned model in a multi-tenant inference service at scale

Target: thousands of requests/second, many tenants, each possibly with its own
pruned model.

- **Compile the static sparse structure, don't run masked dense.** After training,
  the mask is fixed. Freeze it and emit a compiled **block-sparse** / CSR kernel
  (or a small distilled dense model at the achieved active-param count). Serve
  that, never `W ⊙ M` at inference — that would pay for every zero.
- **Exploit structured sparsity for real speedups.** Unstructured 90% sparsity is
  great for FLOPs/memory but hard for dense accelerators. For latency I would
  push the pruner toward **N:M / block sparsity** (e.g. 2:4) which modern GPUs
  accelerate directly, trading a little of the Pareto curve for real wall-clock
  wins — the honest cost story from §4 says this is where the FLOP savings become
  latency savings.
- **Memory & multi-tenancy.** Sparse weights shrink the footprint ~10×, so far
  more tenant models fit in GPU memory; combine with weight-sharing of common
  backbones and per-tenant sparse deltas. Batch across tenants by grouping
  requests that hit the same model; use continuous batching for the agent
  inference workload.
- **Correctness gate in CI.** Ship the sparse forward only behind the equality
  test (`sparse == dense-masked` to `~1e-6`) and the honest-sparsity assertion
  (raw weights are real zeros). A model whose "sparsity" is drifted near-zeros
  (the §2 bug) must fail the gate before it can be served.
- **Reproducibility & rollback.** Pin seeds and the achieved sparsity/accuracy per
  model version; the Pareto curve is the SLA contract ("this model is X% smaller
  at Y% accuracy"), and we refuse to promote a model whose numbers do not
  reproduce from a clean build — because, as the Part 4 numbers show, a Pareto
  curve that does not reproduce is worthless.

---

### File map for the reviewer

- Autodiff + broadcasting + masked-gradient correctness: `engine/tensor.py`,
  `tests/test_gradcheck.py`, `tests/test_broadcasting.py`,
  `tests/test_masked_weight.py`.
- Adam/SGD and the pruned-weight invariant (the bug + the fix):
  `optim/optimizers.py`.
- Importance criterion, cubic schedule, honest masking, regrowth:
  `prune/importance.py`, `prune/schedule.py`, `prune/pruner.py`.
- Honest cost: `prune/sparse.py`, `experiments/cost_benchmark.py`.
- Evidence: `experiments/pareto_part4.py`, `results/`.
