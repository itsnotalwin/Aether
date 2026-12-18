# Session Recovery Report

**Date:** 2026-12-07
**Recovered by:** lead agent (current session)
**Previous session:** Lost/disappeared — work was in progress on two branches

## What Was Recovered

### Branches Found
1. `research/deepseek-aether-001` — R1.E3 + R1.E4 work
2. `research/aether-x-001` — AETHER-X001 work

### GitHub Repository
- Repo: `itsnotalwin/Aether`
- URL: https://github.com/itsnotalwin/Aether
- Remote branches confirmed: `main`, `research/deepseek-aether-001`, `research/aether-x-001`
- PRs: #1 (R1.E3, OPEN), #2 (AETHER-X001, OPEN)
- Tag: `r1e3-reviewed-66f3976`

### R1.E3 Work (deepseek-aether-001 branch)
- **Complete as exploratory work.** 300 exploratory follow-up runs executed (10 kinds × 3 tasks × 10 seeds, 1200 steps) — frozen confirmatory plan specified 3,000 steps + 6,000-step replication; not confirmatory.
- 400 exploratory runs also complete (10 kinds × 8 tasks × 5 seeds, 800 steps).
- Key commit: `66f3976` — R1.E3 complete
- PR #1 is OPEN on this branch.
- All documentation present: ARCHITECTURE.md, RESULTS.md, LIMITATIONS.md, CONTRIBUTION.md, PR-BODY.md, HANDOFF.md, EXPERIMENT-PLAN.md, HYPOTHESES.md, CONTEXT.md
- 717 JSON result files in `experiments/r1e3/results/`
- Key finding (corrected): SCRB's exploratory parity edge (0.999, seeds 0–4) did **not** reproduce on fresh seeds (0.854 bimodal; gru_matched = 1.000). Learned routing wins only on confounded `compose` (+0.277 over matched GRU; task is bag-computable). No general architectural advantage.

### R1.E4 Work (deepseek-aether-001 branch)
- **Corrected infrastructure, no training runs yet.**
- Key commit: `de419e8` — R1.E4 corrected models + tests
- All 36 regression tests pass.
- 10 benchmark tasks with independent reference solvers.
- Stage A/B validation gates complete.
- Stage C screening not started.
- Missing docs: ARCHITECTURE.md, CONTRIBUTION.md, LIMITATIONS.md, RESULTS.md (noted as gaps in HANDOFF.md)

### AETHER-X001 Work (aether-x-001 branch)
- **Complete experimental runs.** 234 raw JSON result files (E1-E6, E8; E7 not executed).
- Key commit: `4c31a7a` — AETHER-X001 audit
- PR #2 is OPEN on this branch.
- Key finding: independently trained modules cannot compose through a shared latent interface without alignment; shared codebook works for short sequences but collapses at L≥64.
- Audit found: header-only 100% accuracy is an artifact (payload tensor still carries state); E4 replacement aggregation only reports L=1; E6 system mismatch (text says private_frame but code uses shared).

### ACL Recovery
- Report at `acl-recovery/acl-report-33d6923c43d44ba1bcec02663adc8715.jsonl`
- ACL issue on `aether-repo/experiments/r1e4/tests` directory (Deny ACE for S-1-1-0 on DeleteSubdirectoriesAndFiles)
- No package allow ACE observed; write_DAC and write_OWNER available
- No ACL repair needed for current operations

### Local Directories
- `aether-repo/` — clone of Aether repo on `research/deepseek-aether-001` branch
- `aether-x-001/` — worktree on `research/aether-x-001` branch
- Both are git repos with clean working trees (except untracked `joint_diag.log` in aether-x-001)

## What Was Missing

1. **No prior session context** — the previous agent session disappeared entirely; no chat history, no tool outputs, no intermediate state.
2. **AETHER-X001 key docs not in remote PR** — at audit start, PR #2 contained only 13 markdown files; Python source, tests, raw/aggregated JSON were local-only.
3. **R1.E4 missing documentation** — ARCHITECTURE.md, CONTRIBUTION.md, LIMITATIONS.md, RESULTS.md not yet written for R1.E4.
4. **No training runs executed** in either R1.E4 or AETHER-X001's E7.
5. **`audit-scripts/` directory does not exist** locally — may have been in the lost session.

## What Was Rebuilt

1. Full directory tree exploration of both branches.
2. Read all key documentation files from both branches.
3. Read ACL recovery report.
4. Cataloged all 717 R1.E3 JSON result files and 234 AETHER-X001 JSON result files.
5. Identified all commits, branches, PRs, and tags.
6. Built this consolidated research documentation.