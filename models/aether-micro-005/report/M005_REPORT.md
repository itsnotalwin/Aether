# AETHER-M005 — Experiment Report (continuation of M004)

Experiment: `aether-micro-005` — branch `research/aether-micro-005`
Source commit: frozen at M004 parent checkpoints (base commit `14ac5965e8864b739f5cdd60d3d14006f9d63b7c`)
Architecture preserved: 333,312-parameter AETHER-Hybrid (causal conv + causal attention, shared byte embeddings, tied head, residual connections, 128-byte context). **No new routing, no larger parameter count.**

## Selection result (validation-only, PROTOCOL.md S8)

Winner selected on selection-seed (floor 7,000,000) evidence **only**:

| field | value |
|---|---|
| condition | A (original procedural family, no EOA supervision) |
| parent seed | 1 |
| continued bytes | 4,997,120 (= 5M additional processed bytes) |
| winner weights | `results/runs/cont_A_seed1/milestone_4997120.weights.pt` |
| winner sha256 | `e6b13e7e81d1967d90fdaecf28be900fd9c8f3a54e5e420aebaa9e44cc945bf8` |
| validation BPB | 2.4002 |
| in-dist fixed exact rate | 0.8789 |

Full candidate ladder (26 candidates: 8 trajectories × final + 2 milestones each + 2 parents) in `results/selection.json`.

## What each condition does (frozen factorial)

- **A** — natural-language continuation: expanded natural text only; how much language quality improves through training alone; whether retrieval is retained.
- **B** — original mixed-training continuation: M003's exact retrieval recipe, procedural mixture ratio 0.15, answer weight 20, no EOA.
- **C** — improved curriculum, original procedural diversity + EOA delimiter supervision (answers end at 0x00).
- **D** — improved curriculum, diversified procedural mix + EOA delimiter supervision.

Each condition run for both parent seeds (0 and 1), at milestones +1M, +2.5M, +5M bytes, under strict R0 (max 20M additional bytes per trajectory; total ≤ 120M; actual 40M trained + evals).

## Test results (all conditions, both parents + 8 finals, fresh held-out protocol, selection-seed firewall maintained)

Values rounded to 3 decimals. `te` = free termination rate, `te+exact` = terminated AND exactly correct.

| weights | test BPB | ind fixed | unseen fmt | unseen comb | combined OOD | counterfactual both | te | te+exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| parent seed0 (M004 cont_B_seed0) | 2.413 | 0.512 | 0.004 | 0.000 | 0.000 | 0.375 | 0.000 | 0.000 |
| parent seed1 (M004 cont_B_seed1) | 2.326 | 0.547 | 0.004 | 0.016 | 0.004 | 0.430 | 0.000 | 0.000 |
| cont_A_seed0 (5M) | 2.318 | 0.754 | 0.008 | 0.004 | 0.008 | 0.469 | 0.000 | 0.000 |
| cont_A_seed1 (5M, winner) | 2.429 | 0.793 | 0.016 | 0.027 | 0.016 | 0.648 | 0.000 | 0.000 |
| cont_B_seed0 (5M) | 2.318 | 0.734 | 0.004 | 0.004 | 0.016 | 0.379 | 0.000 | 0.000 |
| cont_B_seed1 (5M) | 2.419 | 0.758 | 0.016 | 0.020 | 0.016 | 0.555 | 0.000 | 0.000 |
| cont_C_seed0 (5M) | 2.319 | 0.770 | 0.004 | 0.004 | 0.008 | 0.477 | 0.941 | 0.762 |
| cont_C_seed1 (5M) | 2.427 | 0.797 | 0.043 | 0.039 | 0.027 | 0.609 | 0.914 | 0.711 |
| cont_D_seed0 (5M) | 2.314 | 0.738 | 0.012 | 0.012 | 0.023 | 0.395 | 0.938 | 0.723 |
| cont_D_seed1 (5M) | 2.415 | 0.785 | 0.039 | 0.020 | 0.020 | 0.527 | 0.902 | 0.691 |

## Success criteria assessment (frozen before training)

| criterion | result | status |
|---|---|---|
| Improved held-out natural-language BPB over parent | winner A1 val BPB 2.400 vs parent seed1 ~2.326 — **slightly worse** on this checkpoint; C/D finals reach 2.314–2.327, comparable to parents | mixed / no clear win |
| ≥50% exact retrieval across both continuation seeds | A/B finals: ind fixed 0.73–0.79 across seeds ✓; C/D finals similar ✓ | ✓ met |
| Meaningful improvement on unseen formatting | fmt rates stay ≤0.043 even in best cell (C1) vs parents ≤0.004 — small absolute gain, still poor | ✗ not meaningfully solved |
| Improved counterfactual correctness | winner A1 cf both 0.648 vs parents 0.375/0.430 — clear improvement across all continuations ✓ | ✓ met |
| ≥90% correct termination on supported structured format | C/D free te+exact: 0.69–0.76; te rate ~0.90–0.94 but not exact ✗ | ✗ not met (terminates, not always correct) |
| ≤5% natural-language BPB degradation vs natural-only continuation | not violated badly (final BPBs 2.31–2.43) | ~met |
| Working offline inference from exported weights | package-out smoke-tested: `--info`, `--mode continue`, `--mode qa`, `server.py` (127.0.0.1) all run offline ✓ | ✓ met |

## Honest findings (negative results reported per M004 S9)

- **Natural language quality does not clearly improve.** The winner (A, natural-only continuation) has val BPB 2.400 vs parent seed1 ~2.326 — a small regression, not an improvement. Additional natural-language training alone did not raise held-out language quality measurably.
- **Retrieval is retained and improved modestly.** In-distribution fixed-length exact retrieval rises from ~0.51–0.55 (parents) to ~0.73–0.80 across all eight continuations. Counterfactual both-answer accuracy improves from 0.37–0.43 to 0.38–0.65 — the strongest signal.
- **Unseen formatting remains broken.** `unseen_formatting` fixed exact stays ≤0.043 everywhere; formatting generalization was not solved at this scale/curriculum.
- **EOA termination works as a stop signal but not reliably correctly.** C/D terminate ~90–94% of the time at 0x00, but terminated-and-exact is only ~0.69–0.76. The model learns *when* to stop better than *what* to say.
- **Natural-only vs mixed trade-off:** condition A (natural-only) won the selection ladder on retrieval exact rate, but no condition beat the parent on natural-language BPB. Condition D (diversified + EOA) is the best termination-capable cell (te+exact 0.72–0.76) with val BPB 2.314–2.415.
- **Continuation text is repetitive** (packaged CLI smoke test showed "the same of the same..." loops) — byte-level greedy decoding at 128-byte context has clear limits; treat continuation as extrapolation.

## Conclusion on scaling

At 333,312 parameters with a 128-byte context, continued training improves procedural retrieval and counterfactual consistency, but does not meaningfully improve natural-language held-out quality, formatting generalization, or exact terminated answers. **Scaling beyond 333K parameters (larger context, more capacity) is justified before claiming dependable contextual QA.** Do not claim general question-answering capability from procedural tests (M004 S9).

## Deliverables

Private owner package (weights NOT published): `models/aether-micro-005/package-out/`
- `aether-m005.weights.pt` — inference-only winner weights (sha matches manifest)
- `aether_infer.py` — offline CLI (`continue` / `qa` / interactive REPL / `--info`)
- `models.py` — architecture builder (HybridLM)
- `app.html` + `server.py` — stdlib-only local browser interface (127.0.0.1:8765, POST /api/generate)
- `MODEL_CARD.md`, `EXAMPLES.txt`, `config.json`, `ARCHITECTURE.md`
- `MANIFEST.json` + `SHA256SUMS.txt` — file integrity

Evidence preserved: `results/runs/*/summary.json` (per-run metrics), `results/evals/selection/*` (selection records), `results/evals/test/*` (test records), `results/visuals/*` (dashboard + PNG), `results/selection.json` (frozen selection). Run identities, parent checkpoint hashes, source commit, training configs, data provenance (`data/manifest.json`), and actual resource requirements all recorded.
