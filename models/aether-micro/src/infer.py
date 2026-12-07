"""Offline CLI inference for AETHER-M001 checkpoints.

Load a trained checkpoint, enter a prompt, generate autoregressively.
No network, no external APIs. Deterministic with --greedy (or temperature
sampling under an explicit --seed).

Usage:
  py -3 src/infer.py --checkpoint results/runs/m1_seed0/best.pt \
      --prompt "Alice was beginning" --max-new 200 --temperature 0.8
  py -3 src/infer.py --checkpoint ... --info     # metadata only
Checkpoints are trusted-local (torch pickle); never load untrusted files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import VOCAB_SIZE, build_model, count_parameters  # noqa: E402

DEFAULT_CONTEXT_LEN = 128


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"{path}: not an AETHER-M001 checkpoint")
    return ckpt


def model_from_checkpoint(ckpt: dict) -> torch.nn.Module:
    arch = ckpt["arch"]
    cfg = ckpt.get("model_config", {})
    model = build_model(arch, cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def generate_bytes(
    model: torch.nn.Module,
    prompt: bytes,
    max_new: int = 200,
    temperature: float = 0.8,
    greedy: bool = False,
    seed: int = 0,
    context_len: int = DEFAULT_CONTEXT_LEN,
) -> bytes:
    """Autoregressive generation from learned weights only.

    Empty prompt falls back to a single space byte (documented behavior).
    Sampling uses a dedicated Generator seeded by `seed` (reproducible).
    """
    if not prompt:
        prompt = b" "
    gen = torch.Generator().manual_seed(seed)
    out = bytearray(prompt)
    for _ in range(max_new):
        window = bytes(out[-context_len:])
        ids = torch.tensor(list(window), dtype=torch.long).unsqueeze(0)
        logits = model(ids)[0, -1]
        if greedy or temperature <= 0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen).item())
        if not (0 <= nxt < VOCAB_SIZE):
            raise RuntimeError(f"model produced out-of-vocab byte id {nxt}")
        out.append(nxt)
    return bytes(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M001 offline inference")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--greedy", action="store_true", help="argmax decoding (deterministic)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context-len", type=int, default=DEFAULT_CONTEXT_LEN)
    ap.add_argument("--info", action="store_true", help="print checkpoint metadata and exit")
    args = ap.parse_args(argv)

    path = Path(args.checkpoint)
    ckpt = load_checkpoint(path)
    model = model_from_checkpoint(ckpt)
    meta = {
        "checkpoint": str(path),
        "arch": ckpt["arch"],
        "parameters": count_parameters(model),
        "step": ckpt.get("step"),
        "train_bytes": ckpt.get("train_bytes"),
        "seed": ckpt.get("seed"),
        "model_config": ckpt.get("model_config"),
        "metrics": ckpt.get("metrics"),
    }
    if args.info:
        print(json.dumps(meta, indent=2))
        return 0

    prompt = args.prompt.encode("utf-8")
    full = generate_bytes(
        model, prompt,
        max_new=args.max_new,
        temperature=args.temperature,
        greedy=args.greedy,
        seed=args.seed,
        context_len=args.context_len,
    )
    continuation = full[len(prompt):] if len(full) >= len(prompt) else full
    print("--- prompt ---")
    print(prompt.decode("utf-8", errors="replace"))
    print("--- generated continuation ---")
    print(continuation.decode("utf-8", errors="replace"))
    print("--- metadata ---")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
