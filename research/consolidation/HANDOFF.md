# Handoff (2026-12-07) — resume here

You are picking up the AETHER consolidation. Everything needed is in this folder; no prior conversation is required. **Do not run training until Experiments A–B gates in NEXT-EXPERIMENTS.md clear.**

## Gate A status (2026-12-07) — supersedes "documentation correction" state above

Gate A engineering readiness is complete on `research/deepseek-aether-001` (see `research/deepseek-gate-a/GATE-A-VALIDATION.md`):
- Executable R1.E4 pipeline (`experiments/r1e4/src/train.py`): seeded init, cyclic-length curriculum, disjoint eval generator, `run_one`/`ResultStore` recording, CLI.
- Deterministic routing fixed to the actual integer token ID at the current position (`models.py` `_route(..., token_id=x[:, t])`); it previously crashed (float embedding coordinate fed to `gather`). Regression test added.
- Checkpoints now persist the independent data-generator (and python RNG) state; interrupted (step 5/12) vs uninterrupted training verified **bitwise identical** (params, final loss, eval accuracy). Regression tests added.
- Stage-B reconciled in writing (`research/deepseek-gate-a/stage-b-audit-v1.json`): `perm_s3` **accepted** (prior HANDOFF rejection used an unstated threshold; under the frozen ≥95%/within-2pp rule all shortcuts ≈0.32–0.34, shuffled agreement 0.3415); `carry_chain` accepted but flagged (last-token shortcut 0.7545). `experiments/r1e4/HANDOFF.md` Stage-B table corrected.
- Registry corrected (`research/deepseek-gate-a/REGISTRY-CORRECTIONS.md`): 300 `conf_*` R1.E3 records + aggregate changed `confirmatory: true → false` (originals record `"status": "exploratory"`; frozen 3,000-step protocol was never run); task/seed/architecture/steps populated from originals where present; X001 metadata populated from git-object records. No metadata invented.
- Tests: 41/41 pass (36 pre-existing preserved + 5 new). Tiny-batch overfit gate passes (GRU and learned_soft_soft both reach 1.0 on the fixed 8-example batch).
- Proposed screening config frozen for review, **not executed**: `research/deepseek-gate-a/stage-c-screening-v1.json` (8 architectures × 3 tasks × 3 seeds, 400 steps). **No Stage C or confirmatory training has been run.** Next step requires lead-researcher approval.
- `AETHER-experimental-evidence.zip` was not present on this host when searched (Desktop/Downloads/Documents/Music/Pictures, depth 4); nothing was reconstructed. Manifest verification/integration pending owner supply of the file.

## State

- Work lives on branch `research/consolidation-001` in `aether-repo`, stacked on `research/deepseek-aether-001` (`de419e8`). Upstream verified via `git ls-remote origin`: main `53e16eb`, deepseek `de419e8`, x001 `4c31a7a`. PRs #1/#2 OPEN and untouched.
- This pass is **documentation only**: 15 deliverables + corrected summaries + historical record. No merges, no PR closures, no training.
- Python: bare `python` fails on this host (WindowsApps stub); use `py -3`.

## Read in this order

1. `WORKING-MANUSCRIPT.md` — corrected record (10 headline corrections).
2. `CLAIM-EVIDENCE-MATRIX.md` — C-01…C-21 verdicts.
3. `SCIENTIFIC-INTEGRITY-AUDIT.md` + `REPRODUCIBILITY-AUDIT.md` — what was wrong, what blocks runs.
4. `HYPOTHESIS-REGISTRY.md` — original IDs (RESULTS.md relabeling flagged).
5. `NEXT-EXPERIMENTS.md` — ranked A–F plans with gates.

## The three things to remember

1. R1.E3's 300 runs are **exploratory follow-up at 1,200 steps**, not confirmatory (frozen plan: 3,000 + 6,000-step replication). SCRB's 0.999 parity edge **did not reproduce** (0.854 bimodal); PRRT loses to matched GRU on parity/carry8, wins only on confounded `compose`.
2. X001's discrete-efficiency and replacement results are **in-process artifacts of shared objects** (live codebook snap; codecs copied with donor). Original H5 untested; E6 is shared-system, not private_frame@50%.
3. R1.E4 is **infrastructure only** (36 tests, 0 runs) with two live defects: deterministic route passes first token every step (`models.py:150`), and checkpoints don't persist the data-generator RNG.

## Blockers before any new run

- Build R1.E4 training pipeline; fix route-token semantics + checkpoint RNG; reconcile Stage-B gate (`perm_s3`/`carry_chain` rejected) — see NEXT-EXPERIMENTS.md A.
- X001 needs a genuine bytes-only channel (Experiment C) before any transfer claim.

## Acceptance gate (run before claiming done)

```powershell
git -C aether-repo status --short --branch
git -C aether-repo ls-remote origin research/consolidation-001 research/deepseek-aether-001 research/aether-x-001 main
py -m unittest discover -s experiments/r1e4/tests -v  # 36 tests, validation only — from repo root
```

Expected remote HEADs (re-verify; do not assume): main `53e16eb`, deepseek `de419e8`, x001 `4c31a7a`, consolidation = this branch's pushed HEAD. Confirm all 15 deliverable files exist in `research/consolidation/` and `EXPERIMENT-REGISTRY.json` parses (959 records).

## Integration (owner decision — see REPOSITORY-INTEGRATION-PLAN.md)

Preferred: stacked PR consolidation-001 → deepseek-aether-001. Never merge consolidation directly into `main` (768 inherited files). PRs #1/#2 untouched.
