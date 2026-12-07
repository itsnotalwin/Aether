"""Verify X003 deliverables locally and, optionally, against a remote commit.

Usage:
  py -3 scripts/verify_files.py [--remote-ref <ref-or-sha>]

Without --remote-ref, only checks that required files exist locally and
non-empty. With it, also checks every required path is present in
`git ls-tree -r <ref>` for this repository. Exit nonzero on any miss.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]  # aether-x-001/

REQUIRED = [
    "EXPERIMENT-PLAN.md",
    "CONTEXT.md",
    "PROTOCOL3.md",
    "RESULTS.md",
    "LIMITATIONS.md",
    "HANDOFF.md",
    "src/reasons.py",
    "src/packet3.py",
    "src/worker3.py",
    "src/chains3.py",
    "src/continuous.py",
    "src/regops.py",
    "src/regops_alt.py",
    "src/splits3.py",
    "src/codecs3.py",
    "src/gate_e.py",
    "src/packet.py",
    "src/codebook.py",
    "src/models2.py",
    "src/tasks2.py",
    "src/train2.py",
    "tests/test_protocol3.py",
    "tests/test_benchmark3.py",
    "tests/CONTEXT.md",
    "results/splits.json",
    "results/aggregated/phaseB-summary.json",
    "results/aggregated/phaseE-summary.json",
    "results/aggregated/resources.json",
    "results/raw/phaseE_seed0.json",
    "results/raw/phaseE_seed1.json",
    "results/raw/phaseE_seed2.json",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote-ref", default=None)
    args = ap.parse_args()

    prefix = ROOT.relative_to(REPO).as_posix()
    missing_local = []
    for rel in REQUIRED:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing_local.append(rel)
    if missing_local:
        print("MISSING LOCALLY:")
        for rel in missing_local:
            print("  experiments/aether-x003/" + rel)
        return 1
    print(f"local: all {len(REQUIRED)} required files exist and are non-empty")

    if args.remote_ref:
        out = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", args.remote_ref],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        tree = set(out)
        missing_remote = [
            f"{prefix}/{rel}" for rel in REQUIRED
            if f"{prefix}/{rel}" not in tree
        ]
        if missing_remote:
            print(f"MISSING IN {args.remote_ref}:")
            for rel in missing_remote:
                print(" ", rel)
            return 1
        print(f"remote {args.remote_ref}: all {len(REQUIRED)} required files present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
