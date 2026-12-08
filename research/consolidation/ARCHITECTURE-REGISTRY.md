# Architecture Registry (2026-12-07)

## R1.E3 architectures (`experiments/r1e3/` @ `66f3976`, branch `deepseek-aether-001`)

10 kinds × tasks × seeds. Width 24, modules 4, hops 2 (exploratory 800 steps; follow-up 1,200 steps, seeds 10–19).

| Kind | Mechanism | Params (parity) | Known defect (corrected in R1.E4) |
|---|---|---|---|
| `learned` (PRRT) | Central router selects module per hop; soft training, argmax eval | ~14.7k | Train/inference mismatch (`models.py:51-80`); 2 hops vs tied 1 hop |
| `learned_soft` | Soft routing at eval too | ~14.7k | — |
| `fixed` | Deterministic cyclic routing | ~14.7k | Visitation bug (mod-16 cyclic in R1.E4) |
| `random` | Random routing control | ~14.7k | — |
| `scrb` | Sparse communication blocks, halting | n/a | No cell communication; halting without gradients; parity 0.999 exploratory → 0.854 bimodal at 1,200 steps |
| `gru` | Dense GRU baseline (unmatched params) | varies | — |
| `gru_matched` | GRU matched to learned-routing params | 14.6–14.9k | Reference matched baseline; parity 1.000 at 1,200 steps |
| `tied` | All modules share weights (+ encoder variant in early tracks) | 3.7k | Weight-sharing baseline; parity 0.985 at 1,200 steps |
| `tied_matched` | Tied with matched capacity | ~14.7k | — |
| `rim` | Recurrent independent mechanisms | n/a | Shared competition key + shared state (both corrected in R1.E4) |

Also: `encoder_matched` (R1.E1/E2 only) — matched GRU with encoder; key negative control (beats routing on parity).

## R1.E4 corrected models (`experiments/r1e4/src/models.py`, @ `de419e8`)

Corrections vs R1.E3: hard argmax at inference (no soft-train/argmax-eval gap), fixed-route mod-16 cyclic visitation, module-zero emergency fallback removed (abstention with zero logits), RIM distinct mechanism queries + independent latent state, SCRB ACT with halting gradient + per-cell GRU message passing. Runner: canonical config hash (not filename), atomic writes, schema + duplicate checks.

**Open defects (see REPRODUCIBILITY-AUDIT.md):** deterministic route passes `token[:,0]` (first token) at every step (`models.py:150`) while `_route` (`:111`) expects per-example token IDs; `token*(h+1)` on float embeddings mod m is ill-typed. No training loop exists in `src/` — `run_one` takes a caller-supplied `work_fn`.

## AETHER-X001 systems (`experiments/aether-x001/` @ `4c31a7a`, branch `research/aether-x-001`)

| System | Representation | Notes |
|---|---|---|
| `shared` | Shared frozen codebook (extra semantic supervision — orig. H3 confound) | Composes to L32 with snap correction; collapses ≥L64 |
| `private_random` | Independently trained modules, random codebooks | Chance at L≥4 (orig. H2); linear alignment fails (a16 L8 = 0.032) |
| `private_frame` | Independently trained modules, shared frame | Linear 16-anchor alignment works at L8 (snap-on eval) |
| `joint8` | Jointly trained baseline | Degrades smoothly 95%→44%→0% with length |

Channel (`systems.py:_channel`, `packets.py`): FP32 / INT8 / INT4 / discrete payloads + 9-byte header; snap-to-codebook correction at receiver (`snap=True` in E3/E4 evals). Header-only mode returns the tensor unchanged — invalid as an efficiency demo. No serialize→deserialize runtime exists; evaluation passes tensors in-process.

Replacement (`runner.py:150-187`): copies donor module **and** input/output codecs + `repr_id` — not same-convention replacement under the original H5 protocol.
