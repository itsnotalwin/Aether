# AETHER-X003 — LIMITATIONS

## Scope of the negative result

- The Phase E failure is proven only for the frozen architecture family,
  frozen 3,000-step budget, frozen random/factored geometries, and MSE
  codeword training used here. It does not prove that other neural
  architectures, arithmetic-aware embeddings, larger budgets, different
  losses (e.g. classification over register values), curricula, or symbolic-
  neural hybrids cannot generalize compositionally.
- D4's parameter matching is total-storage asymmetric: D4 is one shared
  9,376-param network versus eight 8,352-param modules (66,816 total). Per-use
  FLOPs are comparable (18,432 vs 16,384), and D4 also fits seen data much
  worse, so D4 should be read as a conventional shared-network reference,
  not as a perfectly storage-matched twin of the eight-module systems.
- D3 is explicitly a jointly optimized representation (embeddings trained
  with a probe module, then frozen). Its small advantage over D2 cannot be
  attributed to independently learned module-local representations.
- D2's factorization is externally supplied structure. Perfect transfer on
  INC/DEC/SWAP shows that supplied factorization helps copy-like ops; it is
  not evidence that semantic interoperability emerged unsupervised.
- The benchmark is deliberately small and structured (1,024 states, 8 ops).
  No claim is made about language, open-ended reasoning, larger state spaces,
  or arbitrary tasks.

## Protocol and measurement limitations

- CRC-32 detects accidental corruption only; it provides no authentication,
  integrity against adversaries, or confidentiality.
- Phase B's free-running collapse is measured on preserved X002 checkpoints
  trained for snapped discrete-state use. It demonstrates that those modules
  are not robust continuous communicators; it does not prove every possible
  continuous interface must diverge (e.g. contractive/normalized modules
  trained with drift-in-the-loop could behave differently).
- Phase B rejected free-running programs stop early, so their mean transmitted
  bytes at L1024 are not comparable as “cost to complete”; successful-cost
  comparisons must use snap/discrete rows or uninterrupted lengths.
- Latency numbers are single-machine CPU/subprocess measurements and are
  configuration-sensitive; they were not the basis for any gate.
- D5 storage (32 B) counts formula constants only. It excludes interpreter/
  runtime overhead that any implementation (including neural ones) also needs;
  the comparison is intended to avoid inflating symbolic cost with a fake
  transition table.

## Statistical limitations

- Three exploratory seeds only. Per-seed minima are reported because the gate
  was frozen that way; seed variation for factored models is small, but three
  seeds cannot support tight population confidence intervals.
- The test partition is reported after frozen evaluation. It agrees closely
  with validation (differences <0.01 for D2/D3/D4), but it is not an
  independent replication study.
- Exact-match complete-state accuracy is intentionally strict. ADD ops fail
  almost entirely in the computed register while copying the other register
  perfectly; per-register metrics in raw JSON make that structure explicit.

## What would be needed next (not done in X003)

A follow-up would need a pre-registered change of hypothesis, e.g.
arithmetic-structured register geometry, value-classification losses,
explicit pair-interaction modules, or training with compositional curricula.
Under the X003 frozen plan, simply increasing the budget after seeing the
failure was prohibited and was not done.
