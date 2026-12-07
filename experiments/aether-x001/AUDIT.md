# AETHER-X001 Audit (2026-12-07)

## Scope
Independent completion/integrity audit of PR #2 / commit `5fd51a481f2620aa23084efbcdfb70f6a7b98212` (local worktree inspected; remote PR metadata inspected via GitHub CLI). No large training grid was launched. A small local diagnostic run was executed (shared perm32, d=16, seed=0, 2000 steps; 128 programs/length) to test the header-only/serialization/leakage/collapse claims.

## 1) Worktree / PR state (confirmed)
- Local worktree: `C:\Users\Operations 3\Music\aether\aether-x-001` (branch `research/aether-x-001`, clean after this audit commit except ignored cache/logs).
- PR #2 (`itsnotalwin/Aether`, head `research/aether-x-001`) at audit start contained 13 markdown files only (2 commits: `1ac3bf6`, `5fd51a4`). No Python source, no tests, no raw/aggregated JSON results were on the remote PR.
- Local worktree had untracked implementation/results before this audit: `experiments/aether-x001/src/*.py` (15 source files + 5 diag scripts), `experiments/aether-x001/src/results/raw` (234 JSON), `experiments/aether-x001/src/results/aggregated` (7 JSON), and `joint_diag.log`.
- `.gitignore` ignored `__pycache__/`, `.venv/`, `runs/`, `*.pt`, `.ipynb_checkpoints/`, `.pytest_cache/`. `__pycache__` and `joint_diag.log` were not committed.

## 2) Source hash verification (verified)
SHA-256 hashes recorded in `HANDOFF.md` matched the local source files exactly for all 15 listed files: `aggregate.py, diag.py, diag2.py, diag3.py, diag4.py, diag5.py, evaluate.py, latent_codecs.py, models.py, packets.py, runner.py, smoke.py, systems.py, tasks.py, train.py`.

## 3) Experiment evidence present (verified with caveats)
Raw JSON files present: 234 total (E1=1, E2=30, E3=80, E4=60, E5=15, E6=30, E8=18). Aggregated summaries present for E1/E2/E3/E4/E5/E6/E8. Canonical copies placed under `experiments/aether-x001/results/{raw,aggregated}`; original `src/results` preserved.

Caveats:
- E7 (coordination) not present/executed.
- Joint32 failed to learn (noted in RESULTS) and is not included as a successful run.
- Raw files record config/metrics/git commit/torch version but do not include environment package lockfiles or model checkpoints (by design).

## 4) Header-only 100% accuracy (artifact explained)
Finding: "header-only" is not an actual no-payload ablation in this code.

Evidence (code): `packets.quantize_dequantize()` returns `x` unchanged for `fmt in ("fp32", "header_only")`. `systems.NeuralSystem.run_batch()` applies `_channel` (quantize/noise/snap) to the payload tensor and passes that tensor to modules; it does not route on packet metadata. The only difference for `header_only` is serialized byte accounting (`payload_bytes=0, total_bytes=9`).

Evidence (diagnostic, shared perm32 d=16 seed0, 2000 steps, 128 programs/length):
- fp32 == header_only at every tested length (L1-32 1.0, L64 0.0547, L128 0.0234 in this run).
- True payload ablations collapse to chance: zero payload gives 0.0234/0.0391/0.0469/0.0469/0.0234/0.0156/0.0313 for L1..L128; random payload ~0.008-0.117 (chance ~0.03125).
- Discrete/codebook snapping fixes collapse: `discrete` and `fp32_snap` / `header_only_snap` all 1.0 through L128.

Conclusion: E5's reported "header-only 100%" demonstrates serialization metadata accounting, not that the header alone carries task state. The payload tensor still carried the state.

## 5) Abrupt collapse at L=32 -> L=64 (partially explained)
Evidence (same diagnostic, fp32): per-hop accuracy remains 1.0 through hop 32, then degrades (sampled every 4 hops): L64 hops [1.0,1.0,1.0,1.0,1.0,1.0,1.0,0.9844,0.9688,0.8281,0.5781,0.3672,0.1719,0.0781,0.0625,0.0547]; L128 continues to near-chance. With explicit per-hop snap to nearest codebook, L64/L128 are 1.0 at every sampled hop.

Conclusion: the collapse is consistent with accumulated continuous representation drift (analog error compounding) once trajectories leave the well-supported region; it is correctable by per-hop codebook correction. This is an observed mechanism in this diagnostic, not a proof of the only cause.

## 6) E4 replacement aggregation/reporting (issue confirmed)
Raw E4 files contain full length curves (L1..128) for baseline and replaced systems. The aggregator (`aggregate.py: agg_e4`) records only L=1 baseline/replaced/delta, and RESULTS/HANDOFF report "100% after replacement" for same/frame and also list incompatible/wrong_perm as preserving 100% at L=1.

Raw evidence (seed 0 samples):
- wrong_perm: baseline L1=1.0, replaced L1=1.0 but replaced L4=0.0273, L32=0.0313, L64=0.0430 (collapse).
- incompatible: replaced L1=1.0 but replaced L4=0.0313, L8=0.0234, L32=0.0313, L64=0.0391 (collapse).
- same-convention: L1 remains 1.0 (as reported) but no long-length replacement metric was aggregated/reported.
- partial_coverage: degrades at L=1 as reported.

Conclusion: "wrong_perm/incompatible preserve 100%" is false as a general replacement claim; it is only true at L=1 in these runs and collapses at longer lengths. The report omitted the long-length replacement outcomes.

## 7) Hypothesis reconciliation (issue confirmed)
`HYPOTHESES.md` (original) defines H1-H7 around: useful combined computation through standardized latent interface; independent representations incompatible; shared constraints improve interoperability; small adapters restore compatibility; replaceability without retraining; compact messages retain information across repeated invocations; modular training/replacement engineering advantages.

`RESULTS.md`/handoff use a different H1-H7 labeling (private fails/shared short/joint degrades/linear adapters/random resists/MLP no better/replaceable works). This is a post-hoc relabeling and does not map 1:1 to the original hypotheses. Original H1/H2/H3/H4/H5/H6/H7 are partially addressed by E2/E3/E4/E5/E6/E8 but several are only partially supported or confounded.

## 8) Additional integrity issues
- E6 system mismatch: RESULTS text says "E6: Error Accumulation (perm32, d=16, private_frame, 50% coverage)" but runner `run_e6` builds `NeuralSystem(task, 'shared', ...)` and E6 raw files contain no system field. The saved E6 results are for shared modules, not private_frame.
- E2/E3/E4 used `snap=True` in evaluation (`runner.py`), while E6 used default snap=False and E5 set snap explicitly. This is not stated in RESULTS; it matters because snap is a per-hop codebook correction.
- No tests committed for protocol/leakage/serialization claims. Existing `smoke.py` is a small manual script (also contains a hard-coded user path) and was not run as a CI/test suite.
- "No model checkpoints saved" means runs are not byte-identical replayable without rerun; raw JSONs are evidence of reported runs but not independent reproduction.

## 9) Claims classification (audit)

| Claim | Status | Evidence |
|---|---|---|
| PR #2 contained code/results | False at audit start; fixed in this audit commit | PR file list showed 13 markdown files only |
| Source hashes in HANDOFF match source | Verified | SHA-256 recomputation matched |
| 234 raw result files exist for reported E1-E6,E8 | Verified locally | raw file count by prefix |
| Private composition fails (E2) | Supported by saved results | E2 aggregated/raw: private ~chance, modules 100% |
| Shared composition works to L<=32 then collapses at L>=64 (E2) | Supported by saved results; mechanism partially explained | E2 raw/agg + snap diagnostic |
| Header-only payload achieves 100% because header carries state | Unsupported / artifact | code inspection + zero/random payload diagnostic |
| Discrete/int4/int8 preserve accuracy as reported | Partially supported / needs qualification | E5 raw shows discrete 100% all lengths; int4/int8 degrade at long lengths; discrete snaps to codebook |
| Wrong_perm/incompatible replacement preserves accuracy | False beyond L=1 | E4 raw long-length values collapse |
| Same-convention replacement preserves L=1 | Supported at L=1 only | E4 raw/agg L=1 only |
| E6 private_frame error accumulation | Misreported (actual shared) | runner code + raw schema |
| Hypotheses H1-H7 in RESULTS match original HYPOTHESES.md | False (relabeled) | doc comparison |

## 10) Commands run (small)
- File/hash/count inspection via PowerShell/Python.
- `py -3 experiments/aether-x001/src/audit_integrity.py`
- One diagnostic training/eval run in Python (shared perm32 d=16 seed0, 2000 steps) for header-only/leakage/snap checks. No large grid.

## 11) Not done (blocked by scope/safety)
- No large training grid launched.
- No merge.
- No other active research branch modified.
- No claim of independent reproduction on a clean machine.
