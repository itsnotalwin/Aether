# ARCHITECTURE — R1.E3 (deepseek-001)

All models are **encoder-free**: there is no network that reads the whole sequence before
computation. The only shared, non-module parameters are a minimal symbol embedding, an optional
task embedding, and a readout. Recurrence (where present) happens *through* the modules.

Notation: input sequence `x = (x_1..x_T)`, `x_t ∈ {0..V-1}`; task id `c`; hidden/latent width `d`;
module pool size `M`; symbol embedding `E ∈ R^{V×d}`; task embedding `A ∈ R^{2×d}` (optional);
learned initial latent `z_0 ∈ R^d` (a parameter, **not** a function of the sequence).

--------------------------------------------------------------------------------
## Variant A — PRRT: Packet-Routed Recurrent Transitions
--------------------------------------------------------------------------------
The latent packet `z` is carried symbol-to-symbol; at each symbol one module from a pool of `M`
distinct modules performs the transition. This is the direct "modules do the computation" design.

Per symbol `t = 1..T`:
1. Embed:            `e_t = E[x_t]`                         (minimal, no recurrence)
2. Score modules:    `s_t = W_r [z_{t-1}; e_t] + b_r ∈ R^M`  (router, shared)
3. Availability:     apply mask `m_t ∈ {0,1}^M` (module availability; see fault model)
4. Select:           `i_t = argmax_{i: m_t(i)=1} s_t`       (hard top-1)
5. Transition:       `z_t = g_{i_t}(z_{t-1}, e_t)`          (GRUCell-style module)
6. (optional) multi-hop: repeat 2–5 `H` times per symbol with the *same* `e_t` before advancing.

Readout: `ŷ = W_o z_T` (logits over output classes).

Training gradient: straight-through hard selection,
`gate = onehot(i_t) + (softmax(s_t) - softmax(s_t).detach())`; **all** expert transitions are
evaluated during training (dense) and combined by `gate`; at inference only module `i_t` runs
(true sparse execution). This is the same dense-train / sparse-infer split used in R1.E0–E2, so
training FLOPs ≫ inference FLOPs; we report both and never call training sparse.

Modules `g_i` are GRUCells: `g_i(z,e) = GRUCell_i(z,e)` with independent weights per `i`.
`z_0` is a learned constant. No parameter ever sees the sequence except through the per-symbol
embeddings and the recurrent `z`.

Specialization levers (ablated): router input (`z` only vs `[z;e]`), hop count `H`, load-balance
KL term, train-time topology dropout.

--------------------------------------------------------------------------------
## Variant B — SCRB: Shared-weight Cellular Recurrent Blackboard
--------------------------------------------------------------------------------
A genuinely different hypothesis: **one** shared transition applied repeatedly to a *cellular
blackboard* of `K` cells, with *adaptive per-example depth* (learned halting). Tests "repeated
computational passes", "weight tying", and "adaptive computation depth" rather than "many distinct
modules selected sparsely".

State: blackboard `B ∈ R^{K×d}`, initialized `B_0 = z_0 + 1_K ⊗ e_1` (learned `z_0`, broadcast
symbol). A per-cell learned **role embedding** `ρ_k ∈ R^d` is added so cells differentiate by role
without separate parameters (cellular-automaton flavor).

Unrolled for up to `T_max` steps with learned halting:
1. `h_k = f(B_{k}; ρ_k)` for all cells in parallel, where `f` is a **single shared** GRUCell/MLP
   applied to each cell (weight-tied across cells and across time).
2. Halting head `p = σ(w_h · mean_k h_k + b_h)`; STOP when `p > 1-ε` (per-example adaptive depth),
   with a max-step cap and a ponder cost `λ·(steps/T_max)` added to the loss.
3. Readout `ŷ = W_o mean_k B_{k}`.

Weight-tied by construction: the number of *parameters* is independent of `K` and of the number of
steps. This is the cleanest test of whether repeated passes of a compact shared transformation can
implement state that a comparably-sized but untied model cannot.

--------------------------------------------------------------------------------
## Baselines (required controls)
--------------------------------------------------------------------------------
- `gru` — conventional encoder GRU over the sequence + linear readout. The strong conventional
  control (this is what beat routing in R1.E2).
- `gru_matched` — `gru` with hidden width chosen so total params ≈ PRRT (parameter-matched control).
- `tied` — single shared GRUCell applied per symbol (weight-tied recurrence), readout. No modules.
- `fixed` — PRRT with a deterministic round-robin schedule (no learned router).
- `random` — PRRT with uniform-random module per symbol.
- `learned` — PRRT with learned router (= Variant A).
- `rim` — RIM-like: `N` independent mechanisms, each a private GRUCell with private state; a shared
  top-`k` key/query competition selects active mechanisms per step; active states are broadcast and
  mixed. Simplified from Goyal et al. 2019 (https://arxiv.org/abs/1909.10893).
- `scrb` — Variant B.

## Parameter vs active-parameter accounting
`models.py` reports `total_params` (all parameters) and `active_params` (parameters that actually
run for one example at inference: for PRRT that is the embedding + router + readout + **one**
module; for `gru` it is the whole GRU). Training dense cost is reported separately. We never
equate total params, active params, training FLOPs, and inference FLOPs.

## Prior art (serious, not exhaustive)
Recurrent Independent Mechanisms (Goyal 2019); Universal Transformers (Dehghani 2018, adaptive
depth via ACT); Neural Turing Machines / Differentiable Neural Computers (memory + controller);
Mixture-of-Experts / routing (Shazeer 2017, Fedus 2021 switch); Cellular automata / Neural CA
(Mordvintsev 2020); Petals (Borzunov 2022) and LLMlet (ktock) for distributed inference; BitNet
1.58 (Ma 2024) for later compression. No novelty is claimed for packet routing, recurrence,
weight-tying, MoE, or adaptive depth individually; any contribution must be an empirical result.