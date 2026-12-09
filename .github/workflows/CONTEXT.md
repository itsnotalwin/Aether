# workflows — CONTEXT

Purpose: opt-in GitHub Actions verification for AETHER, not a general-purpose training farm.

Key file: `aether-m003-cpu-validation.yml` runs the M003 offline regression tests and, optionally, a two-step synthetic-fixture training smoke. Its inputs cannot invoke the full research matrix.

Connections: reads `models/aether-micro-003/src/` and `tests/`; installs pinned CPU-only PyTorch plus NumPy. It does not fetch the natural-language corpus, upload checkpoints, commit results, or use repository secrets.

Change and verify: keep `workflow_dispatch` as the only trigger, `contents: read`, a hard job timeout and no artifact upload. Workflow dispatch requires this workflow to exist on the default branch. Results are engineering CI checks, never confirmatory research evidence.