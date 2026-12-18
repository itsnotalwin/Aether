# HYPOTHESES — R1.E3 (deepseek-001)

Each hypothesis is falsifiable and mapped to a concrete test. "Support" requires the stated
comparison to hold with matched budget and ≥5 seeds (exploratory) / ≥10 fresh paired seeds
(confirmatory), reported with uncertainty. Absence of support is a valid, reportable outcome.

- **H1 (Encoder removal enables attribution).** With no shared recurrent encoder, per-symbol
  routed modules can learn state transitions that are genuinely attributable to the modules.
  Test: PRRT (`learned`) beats chance and majority on state/parity at L8; module-ablation
  (remove each module) changes accuracy, proving modules carry computation.
  Falsified if PRRT ≈ chance while `gru` solves the task, or if ablating modules has no effect.

- **H2 (Modules perform useful state transitions).** The module pool implements the recurrence,
  not a leftover encoder. Test: zeroing/permuting module weights degrades accuracy more than
  permuting the router; `tied` (one shared module) is weaker than `learned` at equal params.
  Falsified if `tied` ≥ `learned` at equal params across tasks/seeds.

- **H3 (Learned routing > fixed/random).** Learned dynamic selection outperforms fixed and
  random routing at equal parameter and equal *inference* budget. Test: paired `learned` vs
  `fixed` vs `random` on compositional tasks. Falsified if random/fixed ≥ learned (as in R1.E2).

- **H4 (Advantage over parameter-matched conventional).** PRRT/SCRB beat `gru_matched` on at
  least one OOD length with matched total params. Test: paired comparison, report effect size +
  uncertainty. Falsified if `gru_matched` ≥ variants (the R1.E2 outcome).

- **H5 (Length generalization).** Train 4–8, evaluate 8/16/32/64/128. Any advantage must
  persist or grow with length, not vanish. Falsified if variants collapse to chance at L≥32
  while a baseline does not.

- **H6 (Topology-aware training → resilience).** Training with module dropout yields graceful
  degradation under 25/50/75% module removal vs no-dropout training. Test: removal curves.
  Falsified if dropout-trained ≈ plain under removal, or if random routing is equally robust
  (the R1.E2 outcome — then "robustness" is not evidence for learned routing).

- **H7 (Genuine specialization).** Modules learn *functionally different* operations, shown by
  per-operation routing distributions + functional similarity + swap/duplicate ablations — not by
  pretty routing plots or entropy alone. Falsified if routing is uniform, modules are
  functionally interchangeable (swap/duplicate no change), or entropy is high but behavior
  identical (R1.E2: high entropy ≠ specialization).

- **H8 (Adaptive depth helps — SCRB).** Learned halting gives accuracy/compute advantage over
  fixed-depth SCRB. Falsified if halting collapses to min or max steps with no accuracy gain.

## Decision rule (frozen before confirmatory)
A variant is a *candidate for incorporation* only if, on ≥10 fresh paired seeds with matched
total params and matched *inference* active-params reported separately, it beats the strongest
baseline (`gru_matched` or `tied_matched`) by a margin exceeding paired uncertainty on ≥1
primary OOD metric, OR loses <10 absolute points under 25% whole-module removal while the
baseline loses more. Otherwise the outcome is a bounded negative result. No claim of efficiency,
novelty, or "internet-native" capability without the corresponding measurement.