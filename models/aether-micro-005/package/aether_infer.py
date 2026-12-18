"""AETHER-M005 offline inference CLI (portable, owner-facing).

Two modes, both pure learned-weight generation (greedy argmax over the byte
vocabulary; no database, no external model, no symbolic answer substitution):

  continue   Normal text continuation. Give a prompt; the model extends it
             byte by byte for a fixed number of bytes (default 128). Output
             is verbatim model bytes decoded as UTF-8 with replacement;
             byte 0x00 (EOA) inside a continuation is shown as <EOA>.

  qa         Experimental structured-question mode. The prompt must contain
             facts supplied earlier in the same prompt in supported formats,
             followed by a question. Generation stops at the learned
             end-of-answer delimiter (byte 0x00) or a safety cap. Accuracy
             is limited (see model card); wrong answers are shown as-is.

Examples (from the package root):
  python aether_infer.py --weights aether-m005.weights.pt --mode continue \
      --prompt "The old house at the end of the street "
  python aether_infer.py --weights aether-m005.weights.pt --mode qa \
      --prompt "K:falcon7x V:harbor; Q:falcon7x A:"
  python aether_infer.py --weights aether-m005.weights.pt --mode qa \
      --prompt "Anna keeps the red harbor. What does Anna keep? The "
Note: the trained QA formats are the M003/M004/M005 procedural templates
(K:/Q:, [key=..., <key> =>, remember/recall, COPY) and short-passage
questions of the second form above. Whether the selected checkpoint
learned to stop at EOA depends on its training condition (see MODEL_CARD.md).

Interactive mode: omit --prompt (with --interactive) for a REPL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

EOA_BYTE = 0
CONTEXT_LEN = 128


def build_model(arch: str, cfg: dict):
    # Import here so the packaged file can sit next to models.py.
    import models as M  # noqa
    cfg = dict(cfg)
    out = {}
    for k, v in cfg.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return M.build_model(arch, out)


def load_weights(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    arch = payload.get("arch", "hybrid")
    cfg = dict(payload.get("model_config") or {})
    model = build_model(arch, cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


@torch.no_grad()
def greedy_bytes(model, prompt: bytes, n_bytes: int, *, stop_at_eoa: bool) -> tuple[bytes, bool]:
    window = bytearray(prompt[-CONTEXT_LEN:])
    # Left-pad short prompts with spaces to the full context, matching the
    # exact windowing used by the evaluation harness.
    def frame(win: bytearray) -> torch.Tensor:
        seg = bytes(win[-CONTEXT_LEN:])
        if len(seg) < CONTEXT_LEN:
            seg = b" " * (CONTEXT_LEN - len(seg)) + seg
        return torch.tensor([list(seg)], dtype=torch.long)
    out = bytearray()
    terminated = False
    for _ in range(int(n_bytes)):
        nxt = int(model(frame(window))[0, -1].argmax().item())
        if stop_at_eoa and nxt == EOA_BYTE:
            terminated = True
            break
        out.append(nxt)
        window.append(nxt)
    return bytes(out), terminated


def pretty(b: bytes) -> str:
    return (b.decode("utf-8", "replace")
            .replace("\x00", "<EOA>"))


def run_once(model, mode: str, prompt_text: str, n_bytes: int, max_bytes: int) -> None:
    prompt = prompt_text.encode("utf-8")
    if mode == "continue":
        out, _ = greedy_bytes(model, prompt, n_bytes, stop_at_eoa=False)
        print("--- prompt ---")
        print(prompt_text)
        print("--- continuation (verbatim model bytes) ---")
        print(pretty(out))
    else:  # qa
        out, terminated = greedy_bytes(model, prompt, max_bytes, stop_at_eoa=True)
        print("--- prompt ---")
        print(prompt_text)
        print(f"--- answer (terminated={terminated}) ---")
        print(pretty(out))


def interactive(model) -> None:
    print("AETHER-M005 interactive REPL. Commands:")
    print("  :continue <text>   continue text")
    print("  :qa <text>         ask a structured question (facts in prompt)")
    print("  :quit              exit")
    print("(Byte 0x00 is the learned end-of-answer delimiter, shown as <EOA>.)")
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if line.strip() in (":quit", ":q"):
            break
        if line.startswith(":continue "):
            prompt = line[len(":continue "):]
            out, _ = greedy_bytes(model, prompt.encode("utf-8"), 128, stop_at_eoa=False)
            print(pretty(out))
        elif line.startswith(":qa "):
            prompt = line[len(":qa "):]
            out, terminated = greedy_bytes(model, prompt.encode("utf-8"), 32, stop_at_eoa=True)
            print(f"[{pretty(out)}] terminated={terminated}")
        elif line.startswith(":"):
            print("unknown command; use :continue, :qa, :quit")
        else:
            out, _ = greedy_bytes(model, line.encode("utf-8"), 128, stop_at_eoa=False)
            print(pretty(out))


def main() -> int:
    ap = argparse.ArgumentParser(description="AETHER-M005 offline inference")
    ap.add_argument("--weights", required=True, help="path to aether-m005.weights.pt")
    ap.add_argument("--mode", choices=("continue", "qa"), default="continue")
    ap.add_argument("--prompt", default=None, help="prompt text (one-shot mode)")
    ap.add_argument("--bytes", type=int, default=128,
                    help="continuation bytes (continue mode)")
    ap.add_argument("--max-bytes", type=int, default=32,
                    help="safety cap (qa mode)")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--info", action="store_true",
                    help="print weights metadata and exit")
    args = ap.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"error: weights not found: {weights_path}", file=sys.stderr)
        return 2
    model, payload = load_weights(weights_path)

    if args.info:
        meta = payload.get("metadata", {})
        print(json.dumps({
            "format": payload.get("format"),
            "arch": payload.get("arch"),
            "model_config": payload.get("model_config"),
            "run_identity": payload.get("run_identity", {}),
            "metadata": meta,
            "config_identity_sha256": payload.get("config_identity_sha256"),
        }, indent=2))
        return 0

    if args.interactive and args.prompt is None:
        interactive(model)
        return 0

    prompt = args.prompt
    if prompt is None:
        prompt = input("prompt> ")
    run_once(model, args.mode, prompt, args.bytes, args.max_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
