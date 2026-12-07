# Repository Integration Plan (2026-12-07)

## Current state (verified via `git ls-remote origin`)

| Branch | HEAD | PR |
|---|---|---|
| `main` | `53e16eb` | — |
| `research/deepseek-aether-001` | `de419e8` | #1 OPEN |
| `research/aether-x-001` | `4c31a7a` | #2 OPEN |
| `research/consolidation-001` | `c107110` + consolidation pass | none |

Consolidation is **stacked on** `research/deepseek-aether-001`: `main...HEAD` shows 768 files, almost all inherited R1.E3/R1.E4 work. Merging it into `main` would smuggle in two experimental tracks under a docs label. **Do not do that.**

## Recommended path (owner decision required — not executed here)

Option A (preferred — preserves reviewability): open a **stacked PR** `research/consolidation-001 → research/deepseek-aether-001`. Reviewers see only the consolidation diff (`research/consolidation/`). PRs #1/#2 stay untouched and keep their own review histories. When #1 merges, retarget or merge consolidation accordingly.

Option B (docs-only to main): cherry-pick **only** `research/consolidation/` onto a fresh branch from `main` (`53e16eb`), e.g. `docs/consolidation-001`, and PR that against `main`. The registry/audits cite branch-local paths (R1.E3/R1.E4/X001 live on their branches) — add a one-line provenance note that evidence lives on the cited branches until they merge.

Option C (do nothing yet): keep consolidation local/unmerged until the experimental branches are reviewed. The corrected record is still valid as a working-tree artifact; `HANDOFF.md` carries the resume point.

## Explicitly NOT done in this pass

- No merges into any branch. No PR closures, edits, or comments. No force-pushes.
- No deletion or rewrite of PR #1/#2 branch history.
- No new training runs.

## When merging eventually happens

1. Merge experimental branches first (#1, #2), then consolidation, so path citations resolve on `main`.
2. Re-run acceptance gate (§7 of HANDOFF): `git ls-remote`, file existence, R1.E4 test discovery (36, validation only).
3. Keep `EXPERIMENT-REGISTRY.json` hashes reproducible from the merged tree; regenerate if file bytes change during merge.
