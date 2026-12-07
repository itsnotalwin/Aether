# AETHER-X001 — hypotheses and falsification criteria

Each hypothesis is operationalised on the finite-state tasks in `EXPERIMENT-PLAN.md`.
"Accuracy" means exact match of the final decoded state against the exact solver.

**H1 — Independent modules can perform useful combined computation through a standardized
latent interface.** Operational: `shared` end-to-end accuracy >= 95% at L=8 and >= 90% at
L=128, with individual module accuracy >= 99%. Falsified if L=8 accuracy < 80% despite
>= 99% module accuracy, or if module accuracy itself cannot reach 99%.

**H2 — Independently learned representations are not automatically compatible, even at
matched dimension.** Operational: `private_random` and `private_frame` accuracy <= 15% at
L=4 (chance 3.1%). Falsified if either exceeds 50% at L=4 without an adapter.

**H3 — Shared representation constraints improve interoperability.** Operational: the gap
`shared` minus the best private system is >= 60 percentage points at L=4. Falsified if the
gap is < 20 pp. Confound: a shared codebook is extra semantic supervision; report it.

**H4 — Small alignment adapters restore compatibility using limited paired examples.**
Operational: with `private_frame`, a linear adapter fitted on <= 16 of 32 states recovers
>= 95% of the shared-interface accuracy at L=8, and held-out-state adapter error <= 5%.
With `private_random`, recovery requires 32 anchors. Falsified if frame alignment fails at
32 anchors or random alignment succeeds with <= 8 anchors at L=8.

**H5 — Independently trained replacements preserve system accuracy without full-network
retraining.** Operational: replacing 1, 4, or all 8 modules with same-convention versions
changes L=8 accuracy by <= 2 pp and L=32 by <= 5 pp, with zero retrained parameters in the
remaining modules. Incompatible replacements (private frame, wrong permutation) collapse.
Falsified if same-convention replacement degrades > 10 pp.

**H6 — Compact latent messages retain useful information across repeated invocations.**
Operational: INT8, INT4 and discrete-index payloads stay within 2 pp of FP32 at L=8 for
exact modules; end-to-end accuracy decays approximately as the product of per-hop
accuracies over length; a single weak module produces a length-dependent but bounded-slope
degradation. Falsified if compression costs > 10 pp at L=8, or if accuracy does not decline
with chain length when per-hop accuracy < 100%.

**H7 — Modular training and replacement may offer engineering advantages even when
end-to-end networks achieve greater accuracy.** Operational: independent training reaches
within 2 pp of joint accuracy at L=8 with fewer module invocations, and replacement costs 0
retrained parameters and < 1% of joint retraining wall time. Accuracy superiority is not
assumed; if joint is strictly better at every budget, H7 is reported as not supported on
accuracy but possibly supported on replacement cost.

## Non-hypotheses / explicitly out of scope

Novelty of the idea; learned routing; networking; multi-device execution; energy
efficiency; intelligence or generality. Prior art is reviewed in `CONTRIBUTION.md`.
