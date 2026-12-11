"""Offline CLI inference for AETHER-M003 checkpoints.

Accepts full training checkpoints (trusted-local) and weights-only inference
exports (*.weights.pt, loaded with weights_only=True). Generation is purely
from learned weights: no network, no external APIs, no retrieval, no answer
substitution.

Modes:
  --info           print metadata + run identity + config identity hash
  --prompt "..."   generate a continuation
  --interactive    read one prompt per line from stdin; stream output

  py -3 src/infer.py --checkpoint results/runs/hybrid_mixed_seed0/best.weights.pt \
      --prompt "Alice was beginning" --max-new 200 --temperature 0.8 --top-k 40
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoints import (  # noqa: E402
    INFERENCE_FORMAT, TRAINING_FORMAT, load_inference_weights,
)
from models import (  # noqa: E402
    VOCAB_SIZE, approx_macs_per_position, build_model, count_parameters,
    theoretical_context_positions, theoretical_receptive_field,
)
from text_quality import generation_stats  # noqa: E402

DEFAULT_CONTEXT_LEN = 128


def _model_config_from(payload: dict) -> dict:
    cfg = dict(payload.get("model_config") or {})
    for k, v in list(cfg.items()):
        if isinstance(v, list):
            cfg[k] = tuple(int(x) for x in v)
    return cfg


def load_any_checkpoint(path: Path) -> tuple[torch.nn.Module, dict]:
    probe = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(probe, dict) and probe.get("format") == INFERENCE_FORMAT:
        payload = load_inference_weights(Path(path))
        kind = "weights-only"
    elif isinstance(probe, dict) and probe.get("format") == TRAINING_FORMAT:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        kind = "training (trusted-local)"
    else:
        raise ValueError(f"{path}: not an AETHER-M003 checkpoint")
    arch = payload["arch"]
    model = build_model(arch, _model_config_from(payload))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = {
        "checkpoint": str(path),
        "checkpoint_kind": kind,
        "arch": arch,
        "parameters": count_parameters(model),
        "theoretical_conv_receptive_field": theoretical_receptive_field(model),
        "theoretical_context_positions": theoretical_context_positions(model),
        "model_config": payload.get("model_config"),
        "step": payload.get("step",
                           (payload.get("metadata") or {}).get("step")),
        "train_bytes": payload.get("train_bytes",
                                   (payload.get("metadata") or {}).get("train_bytes")),
        "seed": payload.get("seed",
                            (payload.get("metadata") or {}).get("seed",
                                (payload.get("run_identity") or {}).get("seed"))),
        "condition": (payload.get("run_identity") or {}).get("condition"),
        "procedural_ratio": (payload.get("run_identity") or {}).get("procedural_ratio"),
        "config_identity_sha256": payload.get("config_identity_sha256"),
        "metrics": payload.get("metrics"),
        "best_val_bits_per_byte": payload.get("best_val_bits_per_byte"),
        "metadata": payload.get("metadata") if kind == "weights-only" else None,
        "run_identity": payload.get("run_identity"),
    }
    return model, meta


@torch.no_grad()
def generate_bytes(model: torch.nn.Module, prompt: bytes, max_new: int = 200,
                   temperature: float = 0.8, top_k: int = 0, greedy: bool = False,
                   seed: int = 0, context_len: int = DEFAULT_CONTEXT_LEN,
                   stream: bool = False) -> bytes:
    if not prompt:
        prompt = b" "
    gen = torch.Generator().manual_seed(int(seed))
    out = bytearray(prompt)
    for _ in range(int(max_new)):
        window = bytes(out[-context_len:])
        ids = torch.tensor(list(window), dtype=torch.long).unsqueeze(0)
        logits = model(ids)[0, -1]
        if greedy or temperature <= 0:
            nxt = int(torch.argmax(logits).item())
        else:
            if top_k and int(top_k) > 0:
                k = min(int(top_k), VOCAB_SIZE)
                vals, idx = torch.topk(logits, k)
                logits = torch.full_like(logits, float("-inf")).scatter(0, idx, vals)
            probs = torch.softmax(logits / float(temperature), dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen).item())
        if not (0 <= nxt < VOCAB_SIZE):
            raise RuntimeError(f"model produced out-of-vocab byte id {nxt}")
        out.append(nxt)
        if stream:
            sys.stdout.write(bytes([nxt]).decode("utf-8", errors="replace"))
            sys.stdout.flush()
    return bytes(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M003 offline inference")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0, help="0 = disabled")
    ap.add_argument("--greedy", action="store_true", help="argmax decoding")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context-len", type=int, default=DEFAULT_CONTEXT_LEN)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--info", action="store_true")
    args = ap.parse_args(argv)

    model, meta = load_any_checkpoint(Path(args.checkpoint))
    context_len = int(args.context_len)
    if args.info:
        print(json.dumps(meta, indent=2, default=str))
        return 0
    if args.interactive:
        print("(interactive: one prompt per line; empty line exits)", file=sys.stderr)
        for line in sys.stdin:
            prompt = line.rstrip("\n")
            if not prompt.strip():
                break
            pb = prompt.encode("utf-8")
            t0 = time.perf_counter()
            full = generate_bytes(model, pb, max_new=args.max_new,
                                  temperature=args.temperature, top_k=args.top_k,
                                  greedy=args.greedy, seed=args.seed,
                                  context_len=context_len, stream=True)
            cont = full[len(pb):]
            dt = time.perf_counter() - t0
            sys.stdout.write(f"\n[generated {len(cont)} bytes in {dt:.2f}s "
                             f"({len(cont) / max(dt, 1e-9):.1f} B/s)]\n")
            sys.stdout.flush()
        return 0
    prompt = args.prompt.encode("utf-8")
    t0 = time.perf_counter()
    full = generate_bytes(model, prompt, max_new=args.max_new,
                          temperature=args.temperature, top_k=args.top_k,
                          greedy=args.greedy, seed=args.seed,
                          context_len=context_len, stream=args.stream)
    dt = time.perf_counter() - t0
    continuation = full[len(prompt):] if len(full) >= len(prompt) else full
    print("--- prompt ---")
    print(prompt.decode("utf-8", errors="replace"))
    print("--- generated continuation ---")
    if not args.stream:
        print(continuation.decode("utf-8", errors="replace"))
    print("--- metadata ---")
    meta = {**meta, "generation_wall_time_s": dt,
            "generation_bytes_per_second": len(continuation) / max(dt, 1e-9),
            "temperature": args.temperature, "top_k": args.top_k,
            "greedy": bool(args.greedy), "max_new": args.max_new,
            "generated_utf8": generation_stats(continuation)}
    print(json.dumps(meta, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
