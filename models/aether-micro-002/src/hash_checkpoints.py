"""Record SHA-256 hashes of all local M002 checkpoints (committed evidence).

Walks results/runs/<run>/ for .pt artifacts and writes
results/checkpoint-hashes.json mapping run -> file -> {sha256, bytes}.
Weights themselves stay gitignored/local; hashes pin their identity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_data import sha256_hex  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def main() -> int:
    runs_dir = HERE / "results" / "runs"
    out: dict = {}
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        files = {}
        for f in sorted(run_dir.glob("*.pt")):
            data = f.read_bytes()
            files[f.name] = {"sha256": sha256_hex(data), "bytes": len(data)}
        if files:
            out[run_dir.name] = files
    dest = HERE / "results" / "checkpoint-hashes.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    n = sum(len(v) for v in out.values())
    print(f"hashed {n} checkpoint files across {len(out)} runs -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
