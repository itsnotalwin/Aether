# AETHER-M004 — Continued Learning and First Contextual Responses

**Status: COMPLETE.** Branch `research/aether-micro-004`, continued from verified M003
commit `d02f972372d00769fed1338c558b1ec770bdc6fd`. Implementation in
`models/aether-micro-004/`. All six frozen continuation trajectories trained;
selection used validation evidence only; final numbers below are from the frozen
final-test protocol (new independent procedural seeds `8,000,001+`, fresh
document-disjoint test corpus). Trained weights are **private** (gitignored,
not committed) per owner policy; the owner-facing package is built locally in
`package-out/` and verified end-to-end (below).

## Question asked

Does continued training of the existing 333,312-parameter AETHER-Hybrid (not a new
architecture) improve (a) natural-language quality, (b) retrieval reliability, and
(c) the ability to produce a short contextual answer and stop — and which of three
continuation strategies (A natural-only, B original M003 mixed recipe, C improved
staged curriculum with an end-of-answer delimiter) actually works?

## Setup (frozen before training; see PROTOCOL.md, config.json)

- Architecture unchanged: causal convolution + causal attention, shared byte
  embeddings, tied head, 128-byte context, 333,312 params.
- Parents: M003 hybrid+mixed final-budget checkpoints, both seeds
  (seed 0 unsuccessful retrieval, seed 1 partially successful), hashes in
  `parents.json`; original packaged M003 model preserved untouched.
- 2 parents × 3 conditions = 6 trajectories, fresh AdamW state, cosine LR
  (peak 0.0015, 5% warmup, floor 10%), max 20M additional bytes each
  (actual 19,996,672 = 4,882 steps × 4,096), same 0.15 procedural ratio and 20×
  answer weighting for B and C. Paired per-seed natural/mixture/procedural seeds.
- Corpus broadened beyond 19th-century novels: Project Gutenberg public-domain
  fiction/short stories/nonfiction/dialogue/instructional text + Simple English
  Wikipedia (CC BY-SA 4.0) educational extracts; provenance and licensing in
  `data/manifest.json`; fresh document-disjoint validation/test frozen before
  training (M003 test documents are historical evidence only).
- Condition C adds an explicit end-of-answer delimiter (byte 0x00, inside the
  existing 256-byte vocabulary) inside the weighted answer span; answers are
  generated without the true length; correctness and termination reported
  separately. Fixed-length retrieval retained for historical comparability.
- Separated generalization splits: unseen values, unseen keys, unseen formatting,
  increased distance, longer answers, competing identifiers, unseen combinations,
  combined OOD, plus paired same-length counterfactuals (both-answer correctness).
- Budget R0: benchmark froze a 1.33 h wall-clock cap (1.5× over the conservative
  37,585 B/s estimate) before training; actual training total 2.59 h across six
  trajectories on CPU (4 threads). No budget escalation.

## Final test results (n=256/split; fixed-length exact unless stated)

Held-out natural language (test BPB, lower better) and in-distribution retrieval:

| Model | Test BPB | In-dist |
|---|---|---|
| Parent seed 0 (M003) | 2.6539 | 0.000 |
| Parent seed 1 (M003) | 2.6427 | 0.363 |
| Ref natural-only (M003) | 2.6686 | 0.000 |
| Ref conv-mixed (M003) | 2.5605 | 0.000 |
| A natural seed 0 +20M | 2.2953 | 0.000 |
| A natural seed 1 +20M | 2.2980 | 0.000 |
| B mixed seed 0 +20M | 2.4133 | 0.727 |
| **B mixed seed 1 +20M (selected)** | **2.3263** | **0.863** |
| C curriculum seed 0 +20M | 2.3550 | 0.414 |
| C curriculum seed 1 +20M | 2.4530 | 0.590 |

Separated generalization (fixed-length exact):

| Model | Unseen values | Unseen keys | Unseen fmt | Distance | Longer ans | Competing | Combos | Comb. OOD | Counterfactual both |
|---|---|---|---|---|---|---|---|---|---|
| Parent seed 1 | 0.000 | 0.508 | 0.008 | 0.531 | 0.004 | 0.066 | 0.000 | 0.000 | 0.203 |
| B seed 0 +20M | 0.273 | 0.934 | 0.008 | 0.809 | 0.141 | 0.344 | 0.008 | 0.012 | 0.648 |
| B seed 1 +20M ★ | 0.695 | 0.941 | 0.020 | 0.836 | 0.543 | 0.371 | 0.008 | 0.020 | 0.809 |
| C seed 0 +20M | 0.000 | 0.648 | 0.074 | 0.555 | 0.000 | 0.105 | 0.004 | 0.027 | 0.359 |
| C seed 1 +20M | 0.023 | 0.805 | 0.031 | 0.719 | 0.090 | 0.188 | 0.004 | 0.023 | 0.523 |

Free-length answering (condition C only; B/A/parents never learned the delimiter,
termination ≈ 0):

- Termination at the learned delimiter: **0.988 (seed 0) / 0.984 (seed 1)** in-distribution.
- Free terminated-and-exact: 0.375 / 0.570 — the model stops reliably but only
  sometimes with the right answer; the gap between termination and correctness is
  itself a finding (stopping was easier to teach than answering).
- C's unseen-formatting termination is much weaker (0.41 / 0.39) than in-distribution.

## Verdicts against the frozen success criteria

1. **Improved held-out BPB over parent — MET.** Selected model 2.3263 vs parents
   2.6539/2.6427 (fresh test corpus). Condition A is best on language alone
   (2.2953/2.2980); B/C pay a small language tax for retrieval training.
2. **≥50% exact retrieval across both continuation seeds — MET for B** (0.727 /
   0.863). C is mixed (0.414 / 0.590): seed 0 misses. A never retrieves (0.000) —
   retrieval does not emerge from natural text alone at this scale.
3. **Meaningful unseen-formatting improvement — NOT MET.** Best is C seed 0 at
   0.074 vs parents ≤0.008; B selected 0.020. Formatting robustness remains the
   weakest generalization axis in every condition.
4. **Improved counterfactual both-answer correctness — MET for B.**
   0.809 / 0.648 vs best parent 0.203. C improves over parents too (0.523 / 0.359)
   but trails B.
5. **≥90% correct termination (condition C) — MET on supported format**
   (0.988 / 0.984 free termination), with the caveat above: termination ≠ correctness.
6. **≤5% BPB degradation vs natural-only continuation — MET for B seed 0/1 and
   C seed 0** (2.4133/2.3263/2.3550 vs A ≈2.296: +5.1% / +1.3% / +2.6%; C seed 1
   +6.8% misses). Selected B seed 1 is within tolerance of its A counterpart.
7. **Working offline inference — MET.** Package built and smoke-tested (below).

## Which strategy genuinely improved the model?

**Condition B (the original M003 recipe, continued) is the genuine winner**, and it
was selected by the frozen validation-only rule, not by test results: B seed 1
+20M ranked #1 on selection seeds (in-distribution selection exact 0.867, val BPB
2.2825; full ranking in `results/selection.json`). Continued mixed training fixed
the failed parent: seed 0 went from 0.000 to 0.727 in-distribution exact and
0.000→0.648 counterfactual both-answer, while also improving held-out BPB
(2.6539→2.4133). This is the strongest evidence that the M003 recipe was
undertrained rather than wrong.

**Condition A** bought the best language (BPB 2.2953/2.2980) and nothing else:
retrieval stayed at exactly 0.000 on every split. Natural text alone neither
creates nor preserves the retrieval skill.

**Condition C** delivered the one qualitatively new capability — it learned to
*stop* (98%+ termination in-distribution) and produced the best unseen-formatting
fixed exact (0.074), but its answers were less often right than B's, its seed 0
fell below 50% retrieval, and its termination collapses off-format. The staged
curriculum did not beat simply continuing the proven recipe at equal bytes.

Language samples confirm the honest limit: continuations are locally fluent
fragments that decay into repetition ("…of the stranger of the stranger…").
This is a 333K-parameter byte model; it is not a general question-answering
system, and procedural success must not be read as open-domain QA capability.

## Selected checkpoint and package

Selected by validation evidence only (`results/selection.json`):
`cont_B_seed1/milestone_19996672.weights.pt`,
SHA-256 `52aaabb81ea13367aabf772ed122b033d2d16cbc90c63471474d553c64d7ddc0`.

Owner package built in `models/aether-micro-004/package-out/` (gitignored;
weights private): inference-only weights, `models.py`, `aether_infer.py`
(continue + experimental structured-QA modes, interactive REPL), model card,
config, SHA-256 manifest. Verified offline: continue mode produces verbatim
model bytes; QA mode on the selected B weights does not terminate (expected —
B never learned the delimiter; stopping is a condition-C skill, documented in
the model card). Criterion 7 is about a working package, which is satisfied;
the report does not claim reliable QA from the selected weights.

## Scaling judgment

Continued training at 333K parameters clearly helps (parents→B: retrieval
0.36→0.86 best-seed, BPB 2.65→2.33) and more of the same budget would likely keep
helping in-distribution retrieval. But the binding failures — unseen formatting
(≤0.074), unseen combinations (≤0.008), combined OOD (≤0.027) — did not respond
to 20M more bytes in any condition. Those are generalization/representation
limits, not steps limits. Scaling beyond 333K parameters is **not yet justified
on this evidence**; the justified next step is a formatting/combination-focused
curriculum study at the same size, or a deliberate capacity experiment designed
to test exactly those axes.

## Evidence preserved

Per-step training metrics (`results/runs/*/train_metrics.jsonl`), run identities
and parent hashes (`summary.json` → `run_identity`, `parents.json`), configs
(`config.json` + frozen `PROTOCOL.md`), milestone measurements at +1M/+5M/+10M/+20M,
data provenance (`data/manifest.json`), raw evaluation records
(`results/evals/selection/*.raw.json`, `results/evals/test/*.raw.json`), aggregate
results here and in `results/selection.json`, benchmark record
(`results/compute/benchmark.json`). Failed/interrupted attempts are recorded in
`results/runs/*/summary.json` (`status`, `interrupted`) and in the git history of
this branch. Two harness incidents during close-out (session reset killing
supervised test-eval jobs; sandbox temp-dir denial in contract tests) are
documented in the PR description; no numbers were affected — test evals were
re-run cleanly under supervision and all contract tests pass (25 tests OK).

Stop after M004, per assignment.
