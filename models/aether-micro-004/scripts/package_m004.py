"""AETHER-M004 package builder.

Copies the selection-chosen checkpoint's inference weights into a portable
owner-facing package directory (models/aether-micro-004/package-out/) with:
  aether-m004.weights.pt   inference-only weights (weights_only=True safe)
  models.py                architecture code (verbatim from src/)
  aether_infer.py          offline inference CLI (continue + qa modes)
  model_config.json        architecture specification + run identity
  MODEL_CARD.md            capabilities, limits, honest accuracy notes
  README.md                setup + usage instructions
  SHA256SUMS               SHA-256 manifest of every packaged file

Trained weights stay PRIVATE (not committed unless the owner approves); the
package directory is excluded by .gitignore. This script never publishes.

Usage (repo root, after selection):
  py -3 models/aether-micro-004/scripts/package_m004.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
sys.path.insert(0, str(M004_DIR / "src"))

import common_m004 as C  # noqa: E402

OUT_DIR = M004_DIR / "package-out"
PKG_SRC = M004_DIR / "package"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    sel_path = C.RESULTS_DIR / "selection.json"
    if not sel_path.is_file():
        print("error: results/selection.json missing; run select_m004.py first",
              file=sys.stderr)
        return 2
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    chosen = sel.get("selected")
    if not chosen:
        print("error: no selected candidate in selection.json", file=sys.stderr)
        return 2

    weights_rel = chosen["weights"]
    src_weights = C.M004_DIR.parent / weights_rel
    if not src_weights.is_file():
        print(f"error: selected weights missing: {src_weights}", file=sys.stderr)
        return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst_weights = OUT_DIR / "aether-m004.weights.pt"
    shutil.copyfile(src_weights, dst_weights)
    print(f"copied weights sha={sha256_file(dst_weights)[:16]} -> {dst_weights}")

    # Architecture code (verbatim).
    shutil.copyfile(M004_DIR / "src" / "models.py", OUT_DIR / "models.py")
    # Inference CLI (verbatim from package/).
    shutil.copyfile(PKG_SRC / "aether_infer.py", OUT_DIR / "aether_infer.py")
    # Model config + identity.
    cfg = {
        "experiment": "aether-micro-004",
        "arch": "hybrid",
        "params": 333312,
        "model_config": C.model_config_dict(),
        "context_len": 128,
        "vocab": "raw UTF-8 bytes 0-255; byte 0x00 = trained end-of-answer delimiter (condition C)",
        "selected_run": chosen["run"],
        "selected_continued_bytes": chosen["continued_bytes"],
        "selected_parent_seed": (chosen.get("run_identity") or {}).get("parent_seed")
        if isinstance(chosen.get("run_identity"), dict) else None,
        "selected_weights_sha256": sha256_file(dst_weights),
        "selection_rule": sel.get("rule"),
        "note": "Weights are private owner assets; not committed to git unless the owner approves.",
    }
    (OUT_DIR / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Model card (filled with the verified numbers at packaging time).
    card = f"""# AETHER-M004 Model Card (selected checkpoint)

- **Architecture**: AETHER-Hybrid, 333,312 parameters (unchanged from M003):
  shared byte embedding + 3 dilated causal-conv blocks (1,2,4) + 2 causal
  self-attention blocks, tied byte head, 128-byte context.
- **Selected run**: `{chosen['run']}` (+{chosen['continued_bytes']:,} continued
  bytes; parent M003 seed {cfg['selected_parent_seed']}).
- **Weights SHA-256**: `{cfg['selected_weights_sha256']}`.
- **Selection**: frozen lexicographic rule on selection seeds 9,000,001+
  (in-distribution fixed exact, then unseen-formatting fixed exact, then
  free-length terminated+exact, then validation BPB). Final test seeds were
  not used for selection.

## What it can do

- **Text continuation**: greedy next-byte generation on any prompt up to the
  128-byte context. Output is real (if imperfect) English-like bytes.
- **Structured QA** (experimental): given facts earlier in the same prompt in
  supported formats (K:/Q:, [key=, <key> =>, remember/recall, COPY, or a short
  passage plus question), generate a short answer and stop at the learned EOA
  delimiter (byte 0x00) — trained only in condition C; if the selected run is
  condition A or B, termination is unreliable by construction.

## What it cannot do (honest limits)

- No general question answering. Procedural retrieval success does **not**
  imply open-domain knowledge or reasoning.
- Small context (128 bytes), greedy decoding only, byte-level tokenization.
- Structured QA accuracy is partial; wrong answers are emitted verbatim
  (the interface does not fabricate corrections).
- Continuation may repeat, drift, or produce invalid UTF-8 fragments.

## Usage

See README.md. Offline only: no network, no external model, no database.
"""
    (OUT_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    readme = """# AETHER-M004 — offline inference package

Requirements: Python 3.10+, PyTorch (CPU is sufficient).

## Files
- `aether-m004.weights.pt` — inference-only weights (private; do not commit).
- `models.py` — architecture definition (verbatim, unchanged from M003).
- `aether_infer.py` — inference CLI.
- `model_config.json` — architecture + run identity + selected checkpoint SHA-256.
- `MODEL_CARD.md` — capabilities and honest limits.
- `SHA256SUMS` — integrity manifest.

## Setup
    pip install torch

## Run (one-shot)
    python aether_infer.py --weights aether-m004.weights.pt --mode continue --prompt "The old house at the end of the street "
    python aether_infer.py --weights aether-m004.weights.pt --mode qa --prompt "K:falcon7x V:harbor; Q:falcon7x A:"
    python aether_infer.py --weights aether-m004.weights.pt --mode qa --prompt "Anna keeps the red harbor. What does Anna keep? The "

## Interactive
    python aether_infer.py --weights aether-m004.weights.pt --interactive
Commands: `:continue <text>`, `:qa <text>`, `:quit`.

## Inspect
    python aether_infer.py --weights aether-m004.weights.pt --info
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    # SHA-256 manifest.
    lines = []
    for p in sorted(OUT_DIR.iterdir()):
        if p.name == "SHA256SUMS" or not p.is_file():
            continue
        lines.append(f"{sha256_file(p)}  {p.name}")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"package -> {OUT_DIR} ({len(lines)} files listed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
