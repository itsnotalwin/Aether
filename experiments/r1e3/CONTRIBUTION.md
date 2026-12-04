# R1.E3 — Paper Contribution (working draft)

> Status: working draft for incorporation into the AETHER manuscript. **Not** publication
> ready. All quantitative claims are placeholders until `aggregate.py` populates
> `results/aggregated.json` from the exploratory grid; confirmatory numbers require the
> frozen protocol in `EXPERIMENT-PLAN.md` and ≥10 fresh paired seeds.

## Research question
Does removing the shared recurrent encoder make packet-routed evaluation *cleaner* (R1.E2
confound removed), and do neural modules that each perform a *per-symbol state transition*
— selected by a learned router — produce measurable generalisation or specialisation
benefits over conventional recurrent and weight-tied baselines under matched parameters?

## Independent prior art (summary; full sweep in §Related work)
- **RIM** (Goyal et al., ICLR 2019): N independent mechanisms with top-k key competition and
  broadcast communication; our `rim` baseline is a minimal re-implementation.
- **Universal Transformers** (Dehghani et al., ICLR 2019): adaptive computation depth via
  ACT halting; SCRB's learned halting is a per-example analogue.
- **Neural Cellular Automata** (Mordvintsev et al. 2020): shared local update rule over a
  grid of cells; SCRB's shared cell + role embeddings is a 1-D blackboard analogue.
- **Mixture-of-Experts** (Shazeer et al. 2017; Switch Transformer, Fedus et al. 2021):
  learned sparse routing; PRRT's router is a per-step MoE over recurrent cells.
- **Hypernetworks** (Ha et al. 2017), **NTM/DNC** (Graves et al. 2014/2016), **ACT**
  (Graves 2016): related but distinct; none combine per-symbol learned routing with an
  encoder-free latent transition exactly as PRRT does. A formal novelty claim is **not**
  made; the contribution is the controlled negative result, not the architecture.

## Mathematical formulation
Let a sequence be `x = (x_1,…,x_T)`, `x_t ∈ {0,…,V-1}`. A minimal embedding
`e_t = E[x_t] ∈ R^d` is computed **without recurrence**. A learned constant `z_0 ∈ R^d`
initialises the latent state (not derived from the input). For `t = 1..T` and hop
`h = 1..H`, a router produces a distribution over `M` modules from `r_t = [z_{t-1}; e_t]`
(or `z_{t-1}`):
`π_t = softmax(W_r r_t + b_r)`, with unavailable modules masked to `-∞`. The selected
module `m_t = argmax π_t` (straight-through hard selection) or a soft mixture
`π_t` (ablation) updates the state:
`z_t = Σ_i π_{t,i} · f_i(z_{t-1}, e_t)`, where each `f_i` is a GRU cell
`f_i(z,e) = (1-σ(...))⊙z + σ(...)⊙tanh(...)` (standard GRU update). The readout is
`ŷ = W_o z_T`. Training minimises cross-entropy; inference runs **only** the selected
module per step (sparse), while training charges all experts (dense).

Variant B (SCRB) replaces the router with a **shared** cell `g` applied across `K` blackboard
slots `B ∈ R^{K×d}` with per-slot role embeddings `ρ_k`, ingesting each symbol
`B ← g(B + e_t)` and then settling for an adaptive number of passes with a learned halting
probability `p = σ(w·mean(B))`, accumulating a ponder cost `γ·steps/T_max`.

## Baselines
Conventional encoder GRU (`gru`), weight-tied per-symbol GRU (`tied`), fixed round-robin
routing (`fixed`), random routing (`random`), learned routing (`learned`), parameter-matched
GRU and tied (`gru_matched`, `tied_matched`, sized to PRRT total params), and a RIM-style
top-k key-competition model (`rim`).

## Methodology (summary; see EXPERIMENT-PLAN.md)
Procedural generation with independent pure-Python reference validators (5120 labels
checked). Train length 4–8; evaluate 8/16/32/64/128. Exploratory: 5 seeds; confirmatory:
≥10 fresh paired seeds with separate train/dev/final seeds. Metrics: accuracy vs length,
chance and majority baselines, route entropy, module utilisation, per-module ablation,
whole-module removal at 0/25/50/75%, complete unavailability, active vs total parameters,
invocation counts, wall-clock, peak RSS.

## Results (to be filled)
[TABLE: accuracy at L32/L128 per kind×task, mean±std over seeds]
[TABLE: paired learned−fixed and learned−gru differences with SE]
[TABLE: parameter/active-parameter/time accounting]
[TABLE: fault-tolerance curves]
[TABLE: specialisation / ablation]

## Interpretation (to be filled)
[Pending aggregation. Pre-registered expectation: learned routing will NOT beat fixed
routing once the encoder is removed; the encoder was the source of prior apparent gains.]

## Prior art
See "Independent prior art" above. A serious novelty claim requires a full related-work
sweep; none is made here.

## Reproducibility
CPU-only, torch 2.15.0+cpu, Python 3.12.10, `torch.set_num_threads(1)`. Code + configs +
seeds committed; no weights published. Reproduction commands in HANDOFF.md.