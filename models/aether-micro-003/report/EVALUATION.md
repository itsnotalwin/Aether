# AETHER-M003 evaluation report

Evidence: `results/evaluation.json` (per-checkpoint), `results/aggregates.json`
(group means), `results/model-selection.json`, `report/TABLES.md`.
Protocol and thresholds were frozen before substantive training
(`PROTOCOL.md`, `config.json` proposed_continuation_criteria). All 12 main
trajectories completed (2 seeds x 3 architectures x 2 conditions, 10M bytes
each, milestones 1M/5M/10M). Identity validation passed for all 12
checkpoints under the corrected subset-hash check (see Limitations).

## Headline result

Retrieval-oriented training produced genuine autoregressive retrieval in
exactly one of six mixed checkpoints: hybrid+mixed seed 1 (24.2% exact-copy,
56.3% per-byte on held-out in-distribution items). Every other checkpoint -
including hybrid+mixed seed 0 and all transformer/conv mixed runs - scored
0.000 exact-copy. The hybrid+mixed group mean is therefore 0.121 +/- 0.171.
The frozen 50% exact-copy criterion is NOT met. Held-out-template transfer
is 0.000 for every checkpoint. Counterfactual dependence is real but weak:
the selected model changes its answer in 98.4% of pairs yet gets both sides
exactly right in only 2.3%.

## Language quality (fresh test: Huckleberry Finn, Middlemarch)

| model+condition | test BPB (mean +/- sd) | test next-byte acc | vs trigram baseline (2.871) |
|---|---:|---:|---:|
| hybrid+natural | 2.274 +/- 0.068 | 0.538 | better |
| hybrid+mixed | 2.325 +/- 0.028 | 0.529 | better |
| conv+natural | 2.276 +/- 0.070 | 0.542 | better |
| conv+mixed | 2.300 +/- 0.019 | 0.539 | better |
| transformer+natural | 2.398 +/- 0.092 | 0.514 | better |
| transformer+mixed | 2.475 +/- 0.040 | 0.495 | better |

Baselines (fit on train split only, fresh test): unigram 4.573, bigram 3.519,
trigram 2.871, interpolated n-gram 3.050 bits/byte. All neural models beat
the strongest n-gram baseline. Mixed training costs hybrid ~2.2% relative
test BPB vs its natural control (within the frozen 5% allowance); conv and
transformer pay similar small costs. Parameter counts: hybrid 333,312;
conv 336,384; transformer 335,040 (pairwise spread 0.92%).

Context utilization on natural text is small for every architecture:
9->128 byte fixed-target gain is 0.054 bits (hybrid), 0.005 (conv),
0.045 (transformer); corrected repeat-probe gains are 0.055-0.073 bits for
attention-bearing models and ~0.01 for conv. Attention helps natural-text
context use modestly; it does not produce large gains at this scale/budget.

## Retrieval (genuine autoregressive generation; teacher-forced is diagnostic only)

| model+condition | in-dist exact | in-dist byte | held-out exact | CF change | CF both-exact | distance>=64 exact |
|---|---:|---:|---:|---:|---:|---:|
| hybrid+natural | 0.000 | 0.012 | 0.000 | 0.109 | 0.000 | 0.000 |
| hybrid+mixed | 0.121 +/- 0.171 | 0.299 | 0.000 | 0.648 | 0.012 | 0.128 |
| conv+natural | 0.000 | 0.013 | 0.000 | 0.008 | 0.000 | 0.000 |
| conv+mixed | 0.000 | 0.039 | 0.000 | 0.291 | 0.000 | 0.000 |
| transformer+natural | 0.000 | 0.012 | 0.000 | 0.023 | 0.000 | 0.000 |
| transformer+mixed | 0.000 | 0.045 | 0.000 | 0.551 | 0.000 | 0.000 |

Selected checkpoint detail (hybrid+mixed seed1, final test):
in-distribution exact 0.242, per-byte 0.563; copy task 0.286 exact /
0.622 byte, kv task 0.183 / 0.486; by distance exact: 0-31: 0.250,
32-63: 0.225, 64-95: 0.265, 96-127: 0.217 (flat across distance - attention
is doing the long-range work, not a recency shortcut). By template:
copy_numbered 0.286, kv_compact 0.275, kv_bracket 0.146, kv_remember 0.095.
Held-out templates (kv_arrow, kv_verbose): 0.000 exact, 0.064 per-byte.
Counterfactual: answer_change_rate 0.984, both_exact 0.023,
base_exact 0.176, alt_exact 0.043.

Teacher-forced diagnostic (NOT copy accuracy): selected model TF BPB 2.03
with TF exact 0.242 on in-distribution items; on held-out templates TF BPB
degrades to 5.78 with 0.000 exact - the model cannot even teacher-force
unseen formats, so the failure is representational, not exposure bias.

## Frozen criteria verdicts (hybrid+mixed group means)

| criterion | threshold | observed | pass |
|---|---:|---:|---|
| in-distribution exact-copy | >= 0.50 | 0.121 | NO |
| >= conv+mixed + 0.10 | +0.10 | +0.121 | YES |
| held-out-template exact | >= 0.20 | 0.000 | NO |
| held-out >= conv+mixed + 0.05 | +0.05 | 0.000 | NO |
| distance >=64 exact | >= 0.30 | 0.128 | NO |
| counterfactual change | >= 0.90 | 0.648 | NO |
| counterfactual both-exact | >= 0.50 | 0.012 | NO |
| natural BPB within 5% of control | <= +5% | +2.2% | YES |

Per-checkpoint, the selected model itself meets only the relative-baseline
and (individually) counterfactual-change thresholds. The honest summary:
retrieval-oriented training + hybrid attention produced a real but narrow
and seed-dependent retrieval capability that does not meet the frozen
exploratory thresholds. Criteria were not moved after seeing results.

## Attribution (architecture x training interaction)

- Training data is necessary: no natural-only checkpoint retrieves
  (all 0.000 exact; per-byte <= 0.015). Retrieval skill does not emerge
  from natural text alone at this budget.
- Attention is necessary in this run set: conv+mixed (same data, matched
  params) stayed at 0.000 exact despite 0.039 per-byte; transformer+mixed
  also 0.000 exact (0.045 per-byte). Only hybrid+mixed seed1 crossed into
  exact regeneration. With n=2 seeds this is suggestive, not proof - the
  effect is architecture x data x seed, and seed0 of the same cell failed.
- The hybrid's conv front-end plausibly helps form local key/value tokens
  that attention then addresses; the pure transformer had the worst
  language BPB under mixed training (2.475) and no exact retrieval.
- Natural-language cost of mixed training is small (+1-3% BPB) and similar
  across architectures; it is not the differentiator.

## Resources

- Parameters: hybrid 333,312; conv 336,384; transformer 335,040.
- Weight sizes (float32 state dicts): ~1.29-1.31 MB per export.
- Approx MACs/position: hybrid 377,984; conv 329,984; transformer 387,072
  (assumptions in models.approx_macs_per_position).
- Training wall-clock (10M bytes, CPU): transformer ~260s/run fastest;
  conv ~350-380s; hybrid natural ~440-465s; hybrid mixed seed1 ~330s
  (cached), seed0 ~1,882s (live-stream stalls; same bytes/steps - see
  Limitations). Throughput benchmark froze this budget before training.
- Inference (greedy, single sequence, incl. Python loop): transformer
  ~790-922 B/s, hybrid ~343-390 B/s, conv ~300-340 B/s.

## Generation samples (selected model, verbatim; truncated, marked ...)

Greedy decoding collapses into repetition loops; sampled decoding produces
English-like byte fragments that are usually valid UTF-8 but not coherent.

Prompt: "Alice was beginning to get very tired"
- greedy: " to the subject of the\nconsideration of the street of the street of the street of the subject of the state of the\nsubject of the state of the state of the story of the state of the story of the story of the\nsubject of th..."
- sampled: " her sisters away of\nthe distinguour looking they capable; and than Mr. Darcy these of such about the\nold my hear I do a collections of your diswightes you were there were\nboth in now, and their by desident. Her marry ma..."

Prompt: "Sing to me of the man of many turns"
- greedy: " of the subject of the subject of\nthe subject of the subject of the subject of the subject of the ..."
- sampled: " of his point which the officing of also says.\n\n...Can less who has maken to me, shall superable,... said _you expectable who\nis reportance which give a greated. ...Why could not go with Elizabeth,...\n\nMr. Collins. ..."

Full per-prompt greedy/sampled texts and strict UTF-8 statistics are in
`results/evaluation.json` (generations). Sampled UTF-8 validity was 1.000
for the selected model across the 6 evaluation prompts; greedy repeated
trigram rate averaged 0.833 for hybrid+mixed.

## Selection

`results/model-selection.json` ranks all 12 checkpoints on disjoint
selection seeds (6,000,001-3): hybrid+mixed seed1 first (selection exact
0.250, byte 0.572), all others 0.000 exact. The packaged model is that
checkpoint's best-validation weights (step 2196). Final test metrics above
were computed after selection and were not used to choose it.
