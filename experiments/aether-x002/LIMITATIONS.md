# AETHER-X002 — LIMITATIONS

## Scope limits

- **Finite-state memorization only.** perm32 has 32 states and 8 ops;
  modules are trained on all 32 inputs per op (full-batch, all states
  seen in training). Exhaustive 256/256 correctness is therefore
  memorization over a fully enumerated transition set, composed by
  induction. It is not evidence of generalization, reasoning, or
  general intelligence, and the symbolic table (256 B, exact) strictly
  dominates this system on cost and speed for this benchmark.
- **Shared codebook is a strong precondition.** Interoperability holds
  because all modules are trained against one frozen codebook and
  packets carry its CRC-32 identity. Independently invented
  representations do not interoperate (they correctly abstain).
- **Adapter result is in-sample.** The different-codebook adapter is an
  affine map least-squares-fitted on the same 32 paired codewords used
  to evaluate it (0.833 mean accuracy). No held-out codewords exist in
  a 32-state benchmark, so the adapter number is an existence proof for
  the declared, cost-counted path — not a quality estimate.
- **G3 continuous conditions re-snap indirectly.** The G3 driver
  re-derives each hop's input codeword from the decoded reply index,
  so fp32/int8/int4 chains effectively pass through nearest-codeword
  reconstruction each hop. They verify the wire formats end-to-end but
  are not a pure continuous-latent drift test (G1's fp32 condition
  covers the uncorrected single-step case at 256/256).
- **Local pipes, not a network.** The separate-process boundary uses
  OS pipes on one machine: no serialization-over-sockets latency,
  loss, reordering, or adversarial traffic was tested.
- **Small scale, R0 budget.** 3 seeds, 1 thread, CPU. Latencies are
  local-machine indicative values, not deployment benchmarks.
- **Negative results preserved.** X001's invalid-packet findings stand
  as the audit motivation; Stage D PRRT failed its frozen criteria and
  Stage E was not run. No budget was escalated after any gate.
