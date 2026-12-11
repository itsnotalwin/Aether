# AETHER-M003 — frozen protocol

Frozen 2026-12-08 before substantive training. Machine-readable source of truth:
config.json. Base: verified M002 commit
8197852d5c081b214e96cd357378bce917112ac4.

## Question

Can a 335k-parameter byte-level model move beyond local spelling statistics:
retrieve earlier context and use it to generate the correct answer, while not
degrading natural-language modelling? Which factor produces any improvement —
convolution, attention, their hybrid, or retrieval-oriented training?

## Architectures (exact trainable parameters)

| id | description | parameters |
|---|---|---:|
| hybrid | AETHER-Hybrid: 3 pre-LN local dilated-conv blocks (dilations 1,2,4) then 2 pre-LN causal-attention blocks; learned absolute positions before attention; tied byte head | 333,312 |
| conv | M002-style serial dilated convolution: 6 pre-LN blocks (conv+FFN), dilations 1,2,4,8,16,32; tied head | 336,384 |
| transformer | conventional causal Transformer: 2 pre-LN attention+FFN blocks, d=144, 4 heads, ff=192; tied head | 335,040 |

Target ~335,000 parameters. Deviation from target: hybrid -0.50%, conv +0.41%,
transformer +0.01%. Pairwise spread 0.92% — much tighter than +/-5%.
Parameter matching is not compute matching; MAC estimates and measured
throughput are in ARCHITECTURE.md and results/compute/benchmark.json.

## Data conditions

Both conditions use the SAME natural-language stream, source order and budget:

- A — natural only: 100% natural-language batches.
- B — natural + retrieval: a frozen 15% of supervised target bytes are
  procedural retrieval episodes; 85% natural. Total supervised target bytes and
  budget are identical (10M) across conditions. Natural exposure is therefore
  8.5M vs 10M; natural and procedural byte counts are reported separately.

The procedural generator (src/procedural.py) creates random key->value
definitions, distractors, a repeated key cue and a verbatim answer. Task
families: random identifier recall, earlier key-value association, delayed
string copying, multiple competing identifiers, distractor text, variable
retrieval distances, repeated patterns, previously unseen identifiers and
combinations. Pre-main learnability probe (pure copy_numbered, 20x answer
weighting, 0.31M bytes): hybrid reached fresh teacher-forced answer accuracy
1.000 by step 500 and transformer 0.69 at step 1200, confirming the copy
circuit is learnable at toy scale before the mixed-condition budget is spent.
All answers are produced by learned weights. Values use a
lowercase-only alphabet (keys remain lowercase alnum random ids) to keep the
copy task learnable at a tiny budget. Procedural answer-span target positions
carry 20x loss weight (natural positions 1x); total processed bytes and
supervised target counts are unchanged and this weighting is applied
identically in every mixed run. Windows with 2+ competing definitions add a
second query for a different earlier key when it fits, doubling answer spans.

Data: 12 document-disjoint public-domain training books (7,881,380 body bytes),
2 validation books (selection only), 2 FRESH test books never examined in
M001/M002 (Huckleberry Finn, Middlemarch). M002 test books are historical
development evidence only. Provenance and SHA-256 are in data/manifest.json.

## Bounded training protocol

- CPU only, strict R0, no paid APIs/data/compute.
- Throughput benchmarked first; budget frozen at 12 main trajectories x 10M
  processed bytes (120M total, estimated ~57 min on this machine).
- Pilot: 3 architectures x 2 conditions x seed 0, 500k bytes, to verify
  stability and procedural-task integrity (not part of the 12 main runs).
- Main: 2 paired exploratory seeds x 3 architectures x 2 conditions = 12
  trajectories; checkpoints at 1M / 5M / 10M (actual step-aligned bytes:
  999,424 / 4,997,120 / 9,998,336).
- No budget escalation after unfavorable results. Exact checkpoint/resume
  (model, optimizer, RNG, natural+procedural+mixture cursors, schedule) is
  tested end-to-end.

## Generalization integrity

Evaluation uses disjoint seeds (train >=1,000,000; evaluation >=7,000,000),
previously unseen random keys/values, held-out distractor vocabularies,
held-out formatting templates (kv_arrow, kv_verbose), held-out combinations
(2–3 competing pairs, longer values, wider distance range), variable retrieval
distances and answer positions/lengths. Counterfactual pairs change only the
earlier stored value; the correct generated answer must change. No fixed answer
slot; no symbolic retrieval in the model runtime.

## M002 evaluation defects corrected before training

1. Teacher-forced "exact copy" replaced by genuine autoregressive generation
   accuracy; teacher-forced next-byte loss retained only as a separate
   diagnostic.
2. Repeat-distance probe searches only inside the relevant preceding 128-byte
   window (never the whole dataset).
3. Strict bytes.decode('utf-8') validity (no hard-coded True, no
   errors="replace" validity check).
4. Seed, training budget, step, condition and config identity retained in
   inference exports and evaluation records.
5. Receptive-field text corrected: a 127-position convolution receptive field
   does not see all 128 positions of the input window (the first byte is
   outside the final position's field); attention models reach all 128.
6. Completed runs are validated by identity/budget/milestone/weights metadata
   before being skipped or reused.
7. New scripts/reports use repo-relative portable paths.
8. Retrieval probes run for every primary architecture and both conditions.

Regression tests for all of the above live in tests/.

## Frozen evaluation

- Language: held-out BPB and next-byte accuracy on validation and fresh test;
  repeated-trigram rate; max byte-repeat run; strict UTF-8 validity; prompt
  sensitivity; verbatim samples; unigram/bigram/trigram/interpolated baselines
  fit on train only.
- Context: fixed-target BPB at 9/16/32/64/128-byte contexts; corrected
  repeat-distance probe; earlier-context counterfactual sensitivity.
- Retrieval: autoregressive exact-copy and per-byte accuracy on in-distribution
  and held-out-template procedural items; success by distance; counterfactual
  dependence.
- Resources: parameters, weight bytes, training wall-clock, inference
  throughput, approximate MACs with assumptions, peak working set where
  measurable.

## Model selection (validation evidence only)

Among the 12 main checkpoints, rank by a dedicated procedural SELECTION split
(seeds 6,000,001-3, 128 items each; disjoint from training seeds and from final
evaluation seeds 7,000,001-3), then per-byte retrieval accuracy, then
validation-split BPB. Final test metrics are never used for selection. The
selected checkpoint is evaluated once on final held-out evaluation seeds.

## Proposed continuation criteria (exploratory, frozen)

- >=50% exact-copy on held-out in-distribution procedural items.
- Hybrid+mixed >= conv+mixed + 10 percentage points exact copy.
- Held-out-template exact copy >=20% and >= conv+mixed + 5 points.
- Exact copy at distance >=64 bytes >=30%.
- >=90% of counterfactual pairs change the generated answer; >=50% match their
  own stored value.
- Fresh-test natural BPB no more than 5% worse (relative) than the
  corresponding natural-only control.
- Best model runs offline on CPU in the delivered package.

These are proposed exploratory thresholds, not assumed outcomes. Passing
synthetic retrieval alone does not establish general intelligence or coherent
language understanding.
