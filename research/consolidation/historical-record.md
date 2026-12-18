# Historical Record — R1.E0, R1.E1, R1.E2 (restored 2026-12-07)

These early tracks predate R1.E3 and were missing from prior consolidation summaries. Raw per-run JSON was never committed for E0/E1 and is explicitly absent for E2 — values below are the docs' own aggregates; nothing has been reconstructed.

## R1.E0 — pilot (`experiments/R1.E0.v1.md`, 100 steps, 25 runs)

Decoder-free packet-routing pilot. All cores (learned/fixed/random/tied variants) at ≈ chance: 8.6–9.8% vs 9.09% chance on the pilot task. **Negative pilot** — no architecture learned the task at 100 steps. Evidence level: doc table + seed fractions only; no per-run JSON in GitHub.

## R1.E1 — encoder ablation (`experiments/R1.E1.md`, 300 steps, 90 runs)

- Recall/state tasks: ≈100% for all architectures (encoder not required there).
- Parity (hard task): learned routing 70.27% (bimodal across seeds) < near-matched `tied_matched` 84.96%.
- Takeaway (bounded): removing the encoder already exposes routing weakness on parity; weight-sharing beats learned routing under near-matched params. This anticipates R1.E3's parity result.
- Evidence level: doc aggregates + seed values; per-run JSON not committed.

## R1.E2 — encoder-only control (`experiments/R1.E2.md`, 400 steps, 70 runs)

- Key result: near-matched **encoder-only** beats **all routing variants** on parity (L32 = 100%).
- **Raw evidence missing:** the doc records a SHA-256 for the raw JSON and states "Full raw files are not yet stored in GitHub." Treat E2 numbers as doc-reported (unverified against raw files) until/unless the raw files surface. Do not reconstruct.
- Interpretation (bounded, doc-level): the parity failure of routing is not primarily an encoder artifact — a matched encoder-only model solves it outright. Consistent with, but weaker than, R1.E3 aggregate-verified evidence.

## Continuity note

E0 (chance at 100 steps) → E1 (routing < tied on parity at 300) → E2 (encoder-only = 100% parity at 400) → R1.E3 (1,200-step follow-up: routing loses to matched GRU on parity/carry8). The through-line — learned routing's parity weakness is stable across budgets and tracks — is supported at E1/E3 aggregate level; E0/E2 are doc-level only.
