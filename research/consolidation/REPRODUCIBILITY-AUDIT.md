# Reproducibility Audit (2026-12-07)

## Branch/commit map (verified via `git ls-remote origin`)

| Branch | Commit | Content |
|---|---|---|
| `main` / origin | `53e16eb` | Pre-experiment base |
| `research/deepseek-aether-001` | `de419e8` (tag `r1e3-reviewed-66f3976` → `66f3976`) | R1.E3 + R1.E4 infrastructure; PR #1 OPEN, untouched |
| `research/aether-x-001` | `4c31a7a` | AETHER-X001 E1–E6/E8 + audit; PR #2 OPEN, untouched |
| `research/consolidation-001` | `c107110` + corrected pass | Documentation only; stacked on deepseek-aether-001 |

`main...HEAD` on consolidation shows 768 files — inherited R1.E3/R1.E4 work, **not** consolidation edits. Never merge this branch into `main` as-is (see REPOSITORY-INTEGRATION-PLAN.md).

## Blockers for any new scientific run

1. **No R1.E4 training loop.** `experiments/r1e4/src/` = models/tasks/runner/resources/shortcuts/reference. `run_one(config, work_fn, store)` requires a caller-supplied work function; there is no executable training/validation pipeline to run Stage C.
2. **Deterministic-route token bug (R1.E4).** `models.py:150` passes `token[:,0]` — the first token — for every step, while `_route` (`models.py:111`) expects per-example token IDs: `nominal = (token*(h+1) + t*hops + h) % m`. Applied to float embeddings, `token*(h+1)` mod m is also ill-typed. Fixed/random routing comparisons in R1.E4 are invalid until fixed.
3. **Checkpoint/resume RNG incomplete (R1.E4).** `runner.py` `save_checkpoint`/`load_checkpoint` persist only global torch RNG, not the independent data `torch.Generator` state. Tasks consume caller-supplied generators (`tasks.py:64-69`), so a resumed run repeats/skips data. Fix: persist generator state (and per-worker seeds) in checkpoints.
4. **Stage-B gate disagreement.** Shortcut analysis rejects `perm_s3` and `carry_chain` as order-sensitive probes (HANDOFF table), while plan text treats the gate as passed. Reconcile in writing before freezing Stage C config.
5. **X001 has no byte-only channel.** `serialize()` is byte accounting only; evaluation passes tensors in-process and the receiver snaps against the live shared codebook object (`systems.py:_channel`, `snap=True` in E3/E4). No deserialization into a fresh object exists — "discrete 100% at L128" cannot yet be reproduced as a transfer result.
6. **Packet header wrap (X001).** `packets.py` HEADER_FMT `<BBHHBBB` (9 B): `op_id`/`step` are 1-byte masked fields that wrap past 255. Long chains (>255 steps) silently alias. Fix width or document the limit before L>255 experiments.
7. **No independent clean-machine reproduction** of any track. R1.E3 `peak_rss_kb=0` on Windows is a failed measurement, not data.

## Non-blocking notes

- R1.E4 runner is otherwise sound: canonical config hash (replaces filename-only reuse), atomic writes, schema + duplicate-run checks — subject to blocker 3.
- R1.E4 tests (validation only): `py -m unittest discover -s experiments/r1e4/tests -v` → 36 tests pass. This validates infrastructure, not science.
- Python on this host: bare `python` resolves to a WindowsApps stub and fails; use `py -3` (3.12.10).

## Evidence inventory

- R1.E3: 717 JSON files in `experiments/r1e3/results/` (400 exploratory + 300 follow-up + ablations/diagnostics + 2 aggregates) @ `66f3976`.
- X001: 234 raw records + aggregates on `research/aether-x-001` @ `4c31a7a` (242 JSON files on branch incl. aggregates).
- Per-file SHA-256: `EXPERIMENT-REGISTRY.json` (959 records). X001 hashes computed from git objects without checkout.
- R1.E4: tests only, 0 training runs.
- Missing (do not reconstruct): R1.E2 raw JSON (doc records SHA-256, states files not in GitHub), R1.E0/E1 per-run JSON.

## Counts discipline

1,119 = documented runs/records (25 + 90 + 70 + 400 + 300 + 234), **not** unique training runs: includes E2–E6/E8 evaluation records and diagnostics. Always say "documented runs/records."
