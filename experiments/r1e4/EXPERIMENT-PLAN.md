# R1.E4 staged experiment plan

Protocol version: `r1e4-plan-v1` (7 December 2026). This plan separates validation, exploration and controlled comparison. A later Stage E configuration will be committed before its fresh seeds are executed.

## Common controls

- CPU only, R0; one PyTorch thread for measured training and latency comparisons.
- Explicit paired data seeds across architectures. Training seeds and evaluation seeds are disjoint.
- Cross-entropy over task classes; final-step model selection unless a future frozen plan states otherwise. Test samples never select checkpoints or hyperparameters.
- Record source digest and source commit, complete canonical configuration, status and failures in every result.
- Reuse only an exact full-configuration match. A budget change always creates a new run identifier.
- Preserve raw completed and failed runs. Aggregate per seed before comparing means.

## Stage A — correction and validation gate

1. Verify soft-mixture inference, hard routing with a documented straight-through estimator, soft–hard control, gradients, mask semantics and invocation accounting.
2. Verify fixed round-robin visitation and all availability cases, including no modules and removal during a sequence.
3. Verify RIM-inspired distinct competition, input dependence, exact inactive-state preservation, selection gradients and read-only inactive communication sources.
4. Verify SCRB-FIXED, SCRB-SIMPLE and SCRB-ACT, including per-example halting, remainders, halted-state preservation and nonzero halting-loss gradients.
5. Validate configuration collisions, interrupted writes, schema, duplicate detection and checkpoint resume.
6. Run tiny-batch overfit checks only after unit/gradient tests pass. These are implementation checks, not scientific performance results.

**Gate:** all regression and gradient tests must pass. No substantive training before this gate.

## Stage B — benchmark validation gate

For each task, version, split and width/length regime:

- Compare at least 2,000 generated labels with an independent executable reference solver; target exact agreement.
- Report class frequencies and exact algorithmic reference accuracy (1.0 by construction only after independent agreement).
- Probe majority, length-only, first-token, last-token, token-frequency and bag-of-symbols predictors; compare original labels with labels for shuffled sequences.
- Explicitly test noncommutativity, held-out program combinations, familiar/unseen arithmetic widths, irrelevant suffixes as a separate condition, and unseen graph topologies.
- Reject any proposed order-sensitive task if an order-independent predictor solves it (prespecified flag: at least 95% accuracy or within two percentage points of the exact solver). Lesser shortcuts are reported, not hidden.

**Gate:** reference agreement must be exact and no qualifying primary task may trigger the order-independent-solver rejection rule.

## Stage C — exploratory screening

Small, paired, three-seed runs (`0,1,2`), width 16 unless a parameter-matching control requires another width, 400 steps, batch 32, learning rate 0.003. Start with learned soft–soft, corrected fixed, tied1, tied2 and conventional GRU on `perm_s3`, `registers2`, `routing`, `carry_chain`, and `graph_walk`. Screen SCRB-FIXED/ACT/SIMPLE and RIM-inspired separately on the most informative small tasks rather than immediately filling the full grid.

Routing semantics and router variants are secondary one-variable-at-a-time experiments. Select tasks using discrimination, non-degeneracy, seed stability and failure modes—not by choosing only favorable outcomes. All screening outcomes remain in the report.

## Stage D — budget sensitivity

For selected configurations, record one continuous trajectory at 400, 800, 1,200 and 3,000 steps. Use 6,000 only if the 3,000-step curve leaves a scientifically important ambiguity and CPU budget permits. Checkpoint/resume configuration hashes must match exactly. A single converged seed is not evidence of reliable convergence.

## Stage E — controlled comparison

The exact Stage E JSON will be frozen after C/D and before fresh training. Defaults unless a documented amendment says otherwise:

- Ten fresh paired training seeds `100..109`; at least 4,096 paired held-out evaluation examples per condition.
- Primary endpoint: final-step exact accuracy; secondary endpoints: class-balanced accuracy where relevant, convergence, expected/actual recurrent depth, module evaluations, service availability and measured latency.
- Principal comparisons: learned soft–soft versus corrected fixed; learned soft–soft versus tied2; learned versus parameter-matched tied2/GRU where matching is achievable.
- Minimum scientifically meaningful paired effect: 5 percentage points. Parameter tolerance: ±5%; analytical inference MAC tolerance: ±10%. Report mismatches rather than calling unmatched controls matched.
- Primary tasks and budgets will be selected from validated Stage C/D evidence and explicitly listed in the frozen configuration.
- Report per-seed values, mean, sample SD, paired differences, paired SE, 95% t interval, wins/losses/ties (tie tolerance `1e-6`), paired standardized effect `dz`, failures and convergence. Accuracy is bounded; intervals are uncertainty summaries, not guarantees of normality.
- No confirmatory label if tasks, budgets, seeds, endpoints or architectures are changed after seeing final outcomes. Any necessary change receives a new protocol version and rationale before continuing.

## Stage F — replication preparation

Publish exact CPU commands, frozen configs, source hashes, test counts, raw and aggregated results, expected runtime and a small smoke configuration. Independent review must be able to reproduce numerical records without reusing a different budget or source revision.

## Failure and stopping conditions

Stop a run on non-finite loss, configuration mismatch or invalid labels and retain a failed record. Stop a configuration family after documented repeated optimizer failure, but do not generalize that failure to all scales. If CPU time prevents a planned comparison, report the incomplete seed set and provide commands; never fabricate missing runs or silently reduce the seed count.
