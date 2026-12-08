# AETHER-M003 model card

Selected checkpoint: `hybrid + mixed (retrieval-oriented training), seed 1`,
exported as `model_package/aether_micro003.weights.pt` (weights-only,
loads with `weights_only=True`). Selection used validation evidence only
(disjoint selection seeds 6,000,001-3); final test numbers below were not
used for selection. See `results/model-selection.json`.

## Identity (from the weights file itself)

- arch: hybrid (serial dilated causal conv blocks + causal self-attention)
- parameters: 333,312 (tied byte embeddings/output)
- context: 128 bytes; conv receptive field 15 positions (attention covers
  the full 128-byte window; 127 positions do not cover every position of a
  128-byte window - see ARCHITECTURE.md)
- config_identity_sha256:
  `e11acba80b8ec856c404cbf36bd9cb42dcc8da84619ff02fd9d78cc51e9abbb5`
- checkpoint step: 2196 (best-validation checkpoint of the run)
- train bytes processed (run total): 9,998,336 (1M/5M/10M milestones)
- condition: mixed - 15% procedural retrieval-oriented bytes, 20x answer
  loss weighting; realized procedural fraction 0.145
- seed: 1

## Headline metrics (final held-out evaluation, results/evaluation.json)

| metric | selected model |
|---|---:|
| validation BPB | 2.804 |
| fresh test BPB | 2.345 |
| fresh test next-byte accuracy | 0.525 |
| autoregressive exact-copy (in-distribution procedural) | 0.242 |
| per-byte retrieval accuracy | 0.563 |
| autoregressive exact-copy (held-out templates) | 0.000 |
| counterfactual answer-change rate | 0.984 |
| counterfactual both-exact rate | 0.023 |
| distance >=64 exact (pooled 64-95, 96-127) | 0.256 |
| sampled UTF-8 validity | 1.000 (6/6 prompts) |
| inference throughput (greedy, CPU, incl. Python loop) | ~423 B/s |

Group means (2 seeds) are in report/TABLES.md. For hybrid+mixed the
in-distribution exact-copy mean is 0.121 +/- 0.171 because seed 0 scored
0.000: retrieval emerged in one of two seeds. This is reported, not hidden.

## What this model is / is not

- It does demonstrate learned in-context retrieval: given a stored
  identifier/value earlier in the 128-byte window, it regenerates the value
  autoregressively at 24% exact-copy / 56% per-byte on unseen identifiers
  with seen templates, at all distance buckets (0.22-0.27 exact).
- It does NOT generalize retrieval to held-out formatting templates
  (0.000 exact) and rarely gets both sides of a counterfactual pair exactly
  right (0.023), although its answer almost always changes when the stored
  value changes (0.984).
- Its natural-language generation is byte-level fragments with heavy greedy
  repetition; it is not coherent prose. Sampled text is usually valid UTF-8.
- No retrieval, symbolic lookup, external API, or pretrained weights are
  involved at inference: answers come only from learned weights.

## Runnable offline (CPU)

    py -3 src/infer.py --checkpoint model_package/aether_micro003.weights.pt --info
    py -3 src/infer.py --checkpoint model_package/aether_micro003.weights.pt --prompt "Alice was beginning" --temperature 0.8 --top-k 40

Interactive mode: add `--interactive`. Weights are local only; do not publish
without owner approval.
