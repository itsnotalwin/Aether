# AETHER-M005 — Hypotheses (frozen pre-training, 2026-12-11)

Each hypothesis states a prediction, the observation that would support it,
and the observation that would refute it. Results are reported against these
in `report/M005_REPORT.md` without post-hoc redefinition.

## H1 — Format diversity improves format generalization (main effect B−A, D−C)

**Prediction.** Diversified conditions (B, D) beat their original-recipe
counterparts (A, C) on `unseen_formatting`, `combinations`, and
`combined_ood` fixed exact rates, on both seeds, by a margin outside the
95% CI of the difference.
**Supported if** the diversity main effect is positive on the pooled
two-seed means for at least two of the three splits and non-negative on
both seeds individually.
**Refuted if** diversified ≈ original (within CI) or worse: then 5M bytes of
broader formatting does not teach format-invariant retrieval at 333K scale.

## H2 — EOA supervision does not harm retrieval accuracy (C−A, D−B ≈ 0)

**Prediction.** Adding EOA supervision changes fixed-length exact retrieval
by < 5 points (either direction) on `in_distribution`, while free-length
terminated-and-exact rises from ~0 to a majority rate.
**Supported if** |C−A| and |D−B| fixed-exact differences stay within ±0.05
on both seeds and EOA conditions reach ≥ 50% free terminated-and-exact on
`in_distribution`.
**Refuted if** EOA supervision costs > 5 points of fixed retrieval (delimiter
learning interferes) or fails to produce usable termination (< 50%).

## H3 — Free-length QA becomes possible without oracle length (Q3 of brief)

**Prediction.** EOA conditions answer common structured questions correctly
*and stop* without being given the answer length: free terminated-and-exact
≥ 70% on `in_distribution` (brief target), with termination ≥ 95%.
**Supported if** both D-seed runs (or C) clear the targets on test.
**Refuted if** termination is learned but answers are usually wrong, or
answers are right but un-terminated — either way the owner still cannot ask
the model a question and trust the stopping behaviour.

## H4 — Diversity transfers to genuinely unseen formats, not just trained ones

**Prediction.** Diversified training improves the *held-out* families
(`json_compact`, `table_pipe`, `dialogue_human` wordings in the eval splits)
more than it improves already-trained formats, i.e. the eval-format gap
(in-distribution − unseen-formatting) narrows under B/D relative to A/C.
**Supported if** the gap narrows by ≥ 10 points pooled.
**Refuted if** B/D gains only on formats they trained on: diversity then acts
as memorization breadth, not invariance.

## H5 — Language quality is preserved under the factorial (BPB guardrail)

**Prediction.** Test BPB stays ≤ 2.40 in all conditions and within 5% of the
A-cell mean for B/C/D (no repeat of the M004 B-seed0 breach; per-seed values
reported, worst seed included).
**Supported if** all 8 finals satisfy both bounds.
**Refuted if** any condition trades > 5% BPB for retrieval gains — the
factorial would then need a BPB-aware selection penalty, noted as a
limitation for M006.

## H6 — Compositional and missing-information behaviour differs by diversity

**Prediction.** Diversified conditions outperform original ones on
`compositional` (two-hop) and `missing_information` (immediate-EOA) splits,
because only diversified training contains multi-hop and absent-target
patterns... with the caveat that absent-target training examples exist only
in diversified procedural data if encoded there (see procedural_m005 notes);
compositional two-hop episodes are a diversified-only family.
**Supported if** B/D > A/C on either split beyond CI.
**Refuted if** no measurable difference: those capabilities are not
acquired from 5M bytes at this scale in any condition.
