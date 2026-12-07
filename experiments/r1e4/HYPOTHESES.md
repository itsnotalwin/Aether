# R1.E4 hypotheses

These are testable questions, not expected conclusions. Historical R1.E3 outcomes are exploratory.

- **H1 — order-sensitive composition.** Corrected learned routing may improve some genuinely order-sensitive tasks, but the historical `compose` effect need not replicate.
- **H2 — routing versus recurrence.** Any learned-routing advantage must be tested against corrected fixed routing and a shared cell applied twice per symbol. H2 is supported only if the effect exceeds the prespecified minimum effect under matched controls.
- **H3 — routing semantics.** Soft–soft, hard–hard and soft–hard can differ in optimization and inference cost. Soft–hard is a control, not the default meaning of soft routing.
- **H4 — specialization.** Learned routes may correlate with operation families without explicit labels. Oracle routing is a reference bound, not evidence that learned routing discovered the oracle.
- **H5 — adaptive settling.** SCRB-ACT can receive useful halting gradients and learn example-dependent depth; gradient flow alone does not demonstrate useful adaptation or superiority to fixed settling.
- **H6 — simple recurrence.** A reduced shared-weight recurrence may match or outperform SCRB with blackboard machinery; this is a valid negative result.
- **H7 — independent mechanisms.** A functional RIM-inspired control may change conclusions drawn from the defective R1.E3 baseline. It remains a lightweight control, not an exact reproduction.
- **H8 — unavailability.** Accuracy and service availability must be reported separately. Preserving a latent or abstaining is not restoration of an unavailable module.
- **H9 — efficiency.** Sparse inference can reduce module evaluations without reducing dense training cost. Stored parameters, touched parameters, analytical MACs and measured latency need not rank architectures identically.
- **H10 — robustness.** Effects that do not recur across fresh paired seeds, budgets or tasks are optimization/task-specific findings, not general architectural properties.

## Falsification and bounds

A hypothesis is not universally falsified by one width, budget or seed set. Report exact configurations and uncertainty. A statistically resolved effect below the minimum scientifically meaningful effect is not a practical advantage. Failure to reject a difference is not proof of equivalence.
