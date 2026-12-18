# M004 correction addendum (written at M005 freeze, 2026-12-11)

This addendum documents three defects in the M004 stage from the M005
standpoint. It **does not rewrite any M004 evidence**: M004's config,
reports, selection records, and raw evals remain exactly as committed at
`14ac5965e8864b739f5cdd60d3d14006f9d63b7c`. M005 cites M004 numbers only
with the qualifications below.

## Correction 1 — M004 exceeded its frozen wall-clock budget

M004 froze a wall-clock cap before training
(`models/aether-micro-004/config.json`: cap 4,788.3 s for an estimated
3,192 s of training). The estimate came from a step-throughput benchmark
(~37,600 B/s conservative path). Actual continuation trajectories ran at
~9,400 B/s (e.g. seed-1 condition B: 20M bytes in 2,132 s), because the
benchmark charged raw training steps but not the per-step JSONL writes,
periodic validation BPB passes (every 500k bytes), milestone checkpoint
saves (training + inference exports), and stream refills. Six trajectories
therefore overran the frozen cap in aggregate, and the cap was not enforced
mechanically during the runs.

**M005 correction:** the benchmark (`scripts/benchmark_m005.py`) times the
full end-to-end path including validation, checkpointing, and logging on the
conservative path; the cap is frozen in `config.json` before substantive
training and enforced by the trainer (stop-and-preserve on breach, cumulative
across resumes). See `RESOURCE_ACCOUNTING.md` for the accounting.

## Correction 2 — M004 condition B seed 0 breached the 5% BPB criterion

M004's frozen success criteria included "no more than 5% natural-language
BPB degradation relative to natural-only continuation". The M004 report
noted seed-0 condition B's validation BPB degraded beyond that bound while
its retrieval improved; the selected checkpoint (seed 1) satisfied the
criterion, so the breach did not change the deliverable, but the per-seed
breach stands as recorded negative evidence for seed 0 under the frozen
recipe at 20M bytes.

**M005 correction:** BPB guardrail is a frozen hypothesis (H5) with
per-seed reporting and worst-seed visibility; a breach in any cell is
reported as a failure of that cell, not averaged away.

## Correction 3 — Fixed-length retrieval is not independent QA

M004's headline retrieval metric generates exactly `len(answer)` bytes: the
harness supplies the true answer length (oracle). That measures retrieval
given the answer length, not the ability to decide what to answer or when to
stop. Only M004 condition C additionally learned an EOA delimiter; the
selected checkpoint (condition B) cannot terminate answers on its own.

**M005 correction:** free-length answering (generate until EOA, no oracle
length) is a primary metric with termination and correctness reported
separately and jointly; fixed-length results are labelled "oracle-length"
everywhere in M005 outputs and are used for historical comparability and
the factorial's diversity comparison only.

## What is NOT corrected

M004's data splits, seeds, checkpoint hashes, selection rule, and raw
records are sound and are reused as historical evidence. The M004 parents
are verified by hash in M005 before training (`config.json` §parents).
