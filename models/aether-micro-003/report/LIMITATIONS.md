# AETHER-M003 limitations

## Scientific limitations

- Retrieval is narrow and seed-dependent. Only 1 of 6 mixed checkpoints
  (hybrid+mixed seed1) achieved nonzero exact-copy. The other seed of the
  same cell scored 0.000, so "hybrid+mixed retrieves" is a single-run
  observation with n=2 seeds per group, not an established architecture
  effect. Group means with sd (0.121 +/- 0.171) must be quoted, not the
  selected checkpoint alone.
- No template transfer. Held-out formatting templates scored 0.000 exact
  for every checkpoint, including the selected model, and teacher-forced
  BPB on held-out templates degraded to ~5.8. The learned circuit is bound
  to training formats/keys. Passing in-distribution procedural retrieval
  does not establish general memory, reasoning, or language understanding.
- Counterfactual strength is partial. The selected model changes its
  answer when the stored value changes (0.984) but reproduces both paired
  values exactly only 2.3% of the time (group mean 1.2%). Dependence on the
  correct earlier information is demonstrated in direction, not reliability.
- Language quality is local. All models sit at 2.27-2.48 test bits/byte,
  beat n-gram baselines, and gain only ~0.04-0.05 bits from 9->128 byte
  context on natural text. Greedy generation loops repetitively; sampled
  generation is fragmentary pseudo-English. Nothing here is coherent
  long-form text generation.
- Scale and budget. 128-byte context, ~335k parameters, 10M processed bytes
  per trajectory, CPU-only, strict R0. Results do not extrapolate to larger
  contexts, deeper models, or longer training. The frozen budget was not
  increased after unfavorable pilot results, by design.

## Methodological limitations / defects found and handled

- Identity-hash check bug (fixed). evaluate.py originally hashed the whole
  run.json against the checkpoint's config-identity hash, which is defined
  over the frozen run_identity subset; the check could never pass. It was
  corrected to hash the extracted subset, all 12 checkpoints then validated
  (arch/seed/model_config/subset/hash), and evaluation.json flags were
  patched in place. Metrics were unaffected; the correction is committed
  with a regression test.
- aggregate.py bugs (fixed). Two latent defects were found while producing
  aggregates: an undefined `conv_mixed` reference in criteria_for and a
  missing `_distance_ge64_exact` helper. Both were implemented against the
  real evaluation schema (distance>=64 pools the 64-95 and 96-127 buckets
  by items). Non-ASCII literals in table generation also produced U+FFFD
  replacement characters in report/TABLES.md; literals were made ASCII-safe
  and the file regenerated and verified clean.
- Wall-clock asymmetry. main_hybrid_mixed_seed0 took 1,882s vs ~330s for
  seed1 at identical bytes/steps (9,998,336 bytes, 2,441 steps, no resume).
  Its source_mode was live HTTP streaming, seed1 used the incremental
  cache; network stalls are the plausible cause. Training compute (bytes,
  steps, realized procedural fraction 0.147 vs 0.145) was equivalent, so
  comparisons stand, but wall-clock numbers must not be read as pure
  model speed for that cell.
- Best-checkpoint semantics. Packaged weights are each run's
  best-validation checkpoint (selected model: step 2196, ~9.0M bytes),
  not necessarily the final 10M step. Milestone checkpoints at 1M/5M/10M
  bytes are retained per run for audit.
- Validation/test hygiene. Selection used disjoint seeds 6,000,001-3 and
  the validation split; final test (fresh documents Huckleberry Finn /
  Middlemarch + procedural seeds 7,000,001-3) was evaluated once, after
  selection. M002 test books are reported only as historical_test
  baselines context, not as M003 evidence.

## What would be needed next (not done here; M003 stops)

Demonstrating robust retrieval would require more seeds, held-out-template
training diversity or curriculum changes, and a budget decision made before
the next run matrix - all new protocol decisions, none taken in M003.
