"""Export the selected M003 checkpoint as a portable owner-facing package.

Copies the weights-only inference export, architecture configuration and
metadata into model_package/, writes a SHA-256 manifest, and verifies the
package loads and generates offline (weights_only=True) before finishing.

  py -3 src/export_package.py --selection results/model-selection.json \
      --out model_package
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import load_any_checkpoint  # noqa: E402
from models import build_model, count_parameters  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_checkpoint(selection: dict) -> Path:
    chosen = selection.get("selected") or {}
    first = chosen or (selection.get("ranking") or [{}])[0]
    ckpt = first.get("checkpoint") or first.get("selected_checkpoint")
    if not ckpt:
        raise ValueError(f"ranked[0] lacks checkpoint path: {list(first)}")
    p = Path(ckpt)
    if not p.is_absolute():
        p = HERE / p
    if not p.exists():
        # selection records run_dir-relative paths; resolve via run_dir
        run_dir = first.get("run_dir")
        if run_dir:
            rd = Path(run_dir)
            if not rd.is_absolute():
                rd = HERE / rd
            for name in ("best.weights.pt", "last.weights.pt"):
                if (rd / name).exists():
                    return rd / name
        raise FileNotFoundError(f"selected checkpoint not found: {p}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, default=HERE / "results" / "model-selection.json")
    ap.add_argument("--out", type=Path, default=HERE / "model_package")
    args = ap.parse_args(argv)

    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    ckpt = select_checkpoint(selection)
    model, meta = load_any_checkpoint(ckpt)

    out = Path(args.out)
    if not out.is_absolute():
        out = HERE / out
    out.mkdir(parents=True, exist_ok=True)

    weights_name = "aether_micro003.weights.pt"
    dst_weights = out / weights_name
    shutil.copy2(ckpt, dst_weights)

    arch_cfg = {
        "arch": meta["arch"],
        "model_config": meta.get("model_config"),
        "parameters": count_parameters(model),
        "context_len": 128,
        "theoretical_conv_receptive_field": meta.get("theoretical_conv_receptive_field"),
        "theoretical_context_positions": meta.get("theoretical_context_positions"),
        "seed": meta.get("seed"),
        "condition": meta.get("condition"),
        "procedural_ratio": meta.get("procedural_ratio"),
        "train_bytes": meta.get("train_bytes"),
        "step": meta.get("step"),
        "config_identity_sha256": meta.get("config_identity_sha256"),
        "weights_format": "aether-m003-inference-v1 (weights_only=True)",
        "checkpoint_sha256": sha256_file(dst_weights),
        "checkpoint_bytes": dst_weights.stat().st_size,
    }
    (out / "architecture.json").write_text(
        json.dumps(arch_cfg, indent=2, default=str) + "\n", encoding="utf-8")

    md = {
        "source_checkpoint": str(ckpt),
        "selected_by": "results/model-selection.json (validation evidence only)",
        "selection_rule": selection.get("rule"),
        "arch": meta["arch"],
        "seed": meta.get("seed"),
        "condition": meta.get("condition"),
        "procedural_ratio": meta.get("procedural_ratio"),
        "config_identity_sha256": meta.get("config_identity_sha256"),
        "inference_command": (
            f'py -3 src/infer.py --checkpoint model_package/{weights_name} '
            f'--prompt "Alice was beginning" --max-new 200'),
        "interactive_command": (
            f'py -3 src/infer.py --checkpoint model_package/{weights_name} --interactive'),
    }
    (out / "metadata.json").write_text(
        json.dumps(md, indent=2, default=str) + "\n", encoding="utf-8")

    # SHA-256 manifest over all packaged files.
    manifest = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(out)).replace("\\", "/")] = sha256_file(p)
    (out / "SHA256SUMS.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Verify: fresh weights-only load + one greedy generation.
    payload = torch.load(dst_weights, map_location="cpu", weights_only=True)
    fresh = build_model(payload["arch"],
                        {k: (tuple(v) if isinstance(v, list) else v)
                         for k, v in (payload.get("model_config") or {}).items()})
    fresh.load_state_dict(payload["state_dict"])
    fresh.eval()
    with torch.no_grad():
        ids = torch.tensor([list(b"Alice was beginning")], dtype=torch.long)
        nxt = int(fresh(ids)[0, -1].argmax().item())
    print(f"packaged: {dst_weights} ({dst_weights.stat().st_size} bytes)")
    print(f"arch={meta['arch']} params={count_parameters(model)} "
          f"seed={meta.get('seed')} condition={meta.get('condition')}")
    print(f"verify: weights-only load OK, next-byte id={nxt}")
    print(f"manifest entries: {len(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
