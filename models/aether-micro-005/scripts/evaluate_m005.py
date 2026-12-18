"""AETHER-M005 evaluation (PROTOCOL.md S6).

For one weights file: validation + test natural-language BPB, context
sweep (9/16/32/64/128), language samples, and the 16 procedural splits
(fixed oracle-length generation — historical comparability ONLY — plus
free-length EOA-terminated generation with NO oracle length; the
counterfactual split also scores both-answer correctness where the stored
value changes but prompt length/key are preserved).

Seeds: selection floor 7,000,000, test floor 6,000,000, + split index in
EVAL_SPLITS order (frozen in config.json / procedural_m005). 256 items per
split in the full protocol (--max-items for smoke probes only).

Usage:
  py -3 scripts/evaluate_m005.py --weights <w.pt> --mode selection
  py -3 scripts/evaluate_m005.py --weights <w.pt> --mode test --max-items 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
M005_DIR = HERE.parent
SRC_DIR = M005_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

import common_m005 as C  # noqa: E402
import procedural_m005 as p5  # noqa: E402

SEED_FLOOR = {"selection": p5.SELECTION_SEED_FLOOR, "test": p5.TEST_SEED_FLOOR}
ITEMS_CFG_KEY = {"selection": "selection_items_per_split", "test": "test_items_per_split"}


def load_model(weights: Path):
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = payload.get("model_config") or C.model_config_dict()
    model = C.M.build_model("hybrid", dict(cfg))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


def _frame(prompt: bytes) -> torch.Tensor:
    """128-byte frame: last <=128 bytes, left-padded with spaces (frozen
    convention shared with M003/M004 evaluation)."""
    seq = prompt[-C.CONTEXT_LEN:]
    seq = b" " * (C.CONTEXT_LEN - len(seq)) + seq
    return torch.tensor([list(seq)], dtype=torch.long)


def fixed_generate(model, prompt: bytes, n: int) -> bytes:
    if n <= 0:
        return b""
    seq = _frame(prompt)
    out = bytearray()
    with torch.no_grad():
        for _ in range(n):
            logits = model(seq)
            nxt = int(logits[0, -1].argmax().item())
            out.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)[:, -C.CONTEXT_LEN:]
    return bytes(out)


def free_generate(model, prompt: bytes, max_bytes: int = 32) -> tuple[bytes, bool]:
    """Free-length: stop at learned EOA byte 0x00 (excluded) — no oracle."""
    seq = _frame(prompt)
    out = bytearray()
    terminated = False
    with torch.no_grad():
        for _ in range(max_bytes):
            logits = model(seq)
            nxt = int(logits[0, -1].argmax().item())
            if nxt == C.EOA_BYTE:
                terminated = True
                break
            out.append(nxt)
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)[:, -C.CONTEXT_LEN:]
    return bytes(out), terminated


def per_byte_accuracy(pred: bytes, gold: bytes) -> float:
    if not gold:
        return 1.0 if not pred else 0.0
    return sum(1 for a, b in zip(pred[:len(gold)], gold) if a == b) / len(gold)


def _batched_fixed(model, prompts: list[bytes], lengths: list[int]) -> list[bytes]:
    """Greedy fixed-length generation for a batch of prompts (same frames and
    argmax rule as fixed_generate; items stepped together)."""
    if not prompts:
        return []
    seqs = torch.cat([_frame(p) for p in prompts], dim=0)
    maxn = max(lengths) if lengths else 0
    outs: list[bytearray] = [bytearray() for _ in prompts]
    with torch.no_grad():
        for step in range(maxn):
            logits = model(seqs)
            nxt = logits[:, -1].argmax(dim=-1)
            for i in range(len(prompts)):
                if step < lengths[i]:
                    outs[i].append(int(nxt[i].item()))
            seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)[:, -C.CONTEXT_LEN:]
    return [bytes(o) for o in outs]


def _batched_free(model, prompts: list[bytes], max_bytes: int = 32):
    """Greedy free-length generation for a batch of prompts (same rule as
    free_generate: stop at EOA byte 0x00, excluded). Terminated items are
    frozen and ignored thereafter."""
    if not prompts:
        return [], []
    seqs = torch.cat([_frame(p) for p in prompts], dim=0)
    outs: list[bytearray] = [bytearray() for _ in prompts]
    term = [False] * len(prompts)
    with torch.no_grad():
        for _step in range(max_bytes):
            logits = model(seqs)
            nxt = logits[:, -1].argmax(dim=-1)
            for i in range(len(prompts)):
                if term[i]:
                    continue
                v = int(nxt[i].item())
                if v == C.EOA_BYTE:
                    term[i] = True
                else:
                    outs[i].append(v)
            if all(term):
                break
            seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)[:, -C.CONTEXT_LEN:]
    return [bytes(o) for o in outs], term


def eval_split(model, split: str, n_items: int, seed: int) -> tuple[dict, list[dict]]:
    items = p5.generate_eval_items_m005(n_items, split, seed)
    prompts = [it["prompt"] for it in items]
    answers = [it["answer"] for it in items]
    fixed_preds = _batched_fixed(model, prompts, [len(a) for a in answers])
    free_preds, free_terms = _batched_free(model, prompts)
    cf_items = [it.get("counterfactual") for it in items]
    cf_prompts = [cf["prompt"] if cf is not None else b"" for cf in cf_items]
    cf_answers = [cf["answer"] if cf is not None else b"" for cf in cf_items]
    has_cf = [cf is not None for cf in cf_items]
    cf_fixed_preds = _batched_fixed(model, cf_prompts, [len(a) for a in cf_answers]) \
        if any(has_cf) else [b""] * len(items)
    cf_free_preds, cf_free_terms = (_batched_free(model, cf_prompts)
                                    if any(has_cf) else ([b""] * len(items), [False] * len(items)))
    raw = []
    n_fixed = n_free = n_term = n_term_exact = 0
    fixed_pb = free_pb = 0.0
    n_cf = n_cf_fixed = n_cf_free = 0
    for idx, it in enumerate(items):
        ans = answers[idx]
        fpred = fixed_preds[idx]
        freepred, term = free_preds[idx], free_terms[idx]
        f_ok = fpred == ans
        free_ok = freepred == ans
        rec = {
            "index": idx,
            "key": it["key"].decode("utf-8", "replace"),
            "answer": ans.decode("utf-8", "replace"),
            "template": it.get("template"),
            "task": it.get("task"),
            "distance": it.get("distance"),
            "fixed_pred": fpred.decode("utf-8", "replace"),
            "fixed_exact": bool(f_ok),
            "free_pred": freepred.decode("utf-8", "replace"),
            "free_exact": bool(free_ok),
            "free_terminated": bool(term),
        }
        n_fixed += int(f_ok)
        n_free += int(free_ok)
        n_term += int(term)
        n_term_exact += int(term and free_ok)
        fixed_pb += per_byte_accuracy(fpred, ans)
        free_pb += per_byte_accuracy(freepred, ans)
        if split == "counterfactual" and it.get("counterfactual") is not None:
            cf = it["counterfactual"]
            cf_fpred = cf_fixed_preds[idx]
            cf_freepred, cf_term = cf_free_preds[idx], cf_free_terms[idx]
            cf_fixed_ok = cf_fpred == cf["answer"]
            cf_free_ok = cf_freepred == cf["answer"] and cf_term
            rec["cf_answer"] = cf["answer"].decode("utf-8", "replace")
            rec["cf_fixed_pred"] = cf_fpred.decode("utf-8", "replace")
            rec["cf_fixed_exact"] = bool(cf_fixed_ok)
            rec["cf_free_pred"] = cf_freepred.decode("utf-8", "replace")
            rec["cf_free_terminated"] = bool(cf_term)
            rec["cf_free_terminated_and_exact"] = bool(cf_free_ok)
            n_cf += 1
            n_cf_fixed += int(f_ok and cf_fixed_ok)
            n_cf_free += int((term and free_ok) and cf_free_ok)
        raw.append(rec)
    n = len(items)
    summary = {
        "n": n,
        "seed": seed,
        "fixed_exact_rate": n_fixed / n if n else 0.0,
        "fixed_per_byte_accuracy": fixed_pb / n if n else 0.0,
        "free_exact_rate": n_free / n if n else 0.0,
        "free_per_byte_accuracy": free_pb / n if n else 0.0,
        "free_termination_rate": n_term / n if n else 0.0,
        "free_terminated_and_exact_rate": n_term_exact / n if n else 0.0,
    }
    if split == "counterfactual":
        summary["both_fixed_exact_rate"] = n_cf_fixed / n_cf if n_cf else 0.0
        summary["both_free_terminated_exact_rate"] = n_cf_free / n_cf if n_cf else 0.0
    return summary, raw


def context_sweep(model, data: bytes) -> dict:
    """BPB at truncated context lengths (PROTOCOL S6 context utilization).

    At 128 this is the standard strided eval; at smaller lengths the same
    strided windows are scored with only the last `ctx` bytes as context
    (approximation, labelled as such)."""
    out = {}
    for ctx in (9, 16, 32, 64, 128):
        if ctx == 128:
            res = C.eval_bpb(model, data, seed=99)
            out[str(ctx)] = {"bits_per_byte": res["bits_per_byte"],
                             "next_byte_accuracy": res["next_byte_accuracy"],
                             "method": "strided_ctx128"}
        else:
            # Batched capped approximation: sample up to 256 strided 128-byte
            # windows (seed 99, same stream as eval_bpb); score only targets
            # whose true context is >= ctx, but present a 128-frame of spaces
            # followed by the last ctx bytes before the target, so smaller
            # ctx values see less true context. Labelled approximation.
            import random as _random
            rng = _random.Random(99)
            span = C.CONTEXT_LEN // 2
            starts = list(range(0, max(0, len(data) - C.CONTEXT_LEN - 1), span))
            rng.shuffle(starts)
            starts = starts[:256]
            tot_nll = 0.0
            tot_tok = 0
            correct = 0
            model.eval()
            with torch.no_grad():
                for s in starts:
                    for off in range(span):
                        pos = s + off  # target byte index in data
                        if pos < ctx or pos + 1 >= len(data):
                            continue
                        frame = data[pos - ctx:pos + 1]  # ctx context + target placeholder
                        # model sees frame[:-1] (length ctx) padded to 128
                        seq = frame[:-1]
                        seq = b" " * (C.CONTEXT_LEN - len(seq)) + seq
                        x = torch.tensor([list(seq)], dtype=torch.long)
                        logits = model(x)
                        lp = torch.log_softmax(logits[0, -1], dim=-1)
                        tgt_b = data[pos + 1] if False else data[pos]
                        tot_nll += float(-lp[tgt_b].item())
                        tot_tok += 1
                        correct += int(int(lp.argmax().item()) == tgt_b)
            out[str(ctx)] = {
                "bits_per_byte": (tot_nll / tot_tok / 0.6931471805599453) if tot_tok else None,
                "next_byte_accuracy": (correct / tot_tok) if tot_tok else None,
                "method": "truncated_context_approx",
                "n_target": tot_tok,
            }
    return out


def trigram_repeat_rate(text: bytes) -> float:
    if len(text) < 4:
        return 0.0
    grams = [text[i:i + 3] for i in range(len(text) - 2)]
    seen = set()
    reps = 0
    for g in grams:
        if g in seen:
            reps += 1
        seen.add(g)
    return reps / max(1, len(grams))


def utf8_strict_ok(text: bytes) -> bool:
    try:
        text.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


LANG_PROMPTS = [
    b"The old house at the end of the street ",
    b"Water is made of two gases: hydrogen and ",
    b"Dear Mary, I am writing to tell you that ",
    b"To make bread, first take the flour and ",
]


def language_samples(model) -> dict:
    model.eval()
    samples = []
    reps = []
    utf8s = []
    t0 = time.perf_counter()
    for prompt in LANG_PROMPTS:
        gen = C.generate_greedy(model, prompt, 128)
        samples.append({
            "prompt": prompt.decode("utf-8", "replace"),
            "continuation": gen.decode("utf-8", "replace"),
            "trigram_repeat_rate": trigram_repeat_rate(gen),
            "utf8_strict_ok": utf8_strict_ok(gen),
        })
        reps.append(trigram_repeat_rate(gen))
        utf8s.append(bool(utf8_strict_ok(gen)))
    dt = time.perf_counter() - t0
    return {
        "samples": samples,
        "mean_trigram_repeat_rate": sum(reps) / max(1, len(reps)),
        "utf8_strict_ok_rate": sum(int(u) for u in utf8s) / max(1, len(utf8s)),
        "inference_bytes_per_second": (128 * len(LANG_PROMPTS) / dt) if dt > 0 else None,
    }


def safe_stem(payload: dict, weights: Path) -> str:
    run = (payload.get("metadata") or {}).get("run") or \
        (payload.get("run_identity") or {}).get("run") or "weights"
    return f"{run}__{weights.stem}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=("selection", "test"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--max-items", type=int, default=0,
                    help="cap procedural items/split (smoke probes); 0 = full protocol")
    ap.add_argument("--skip-procedural", action="store_true")
    ap.add_argument("--skip-language", action="store_true")
    args = ap.parse_args()

    cfg = C.load_config()
    cfg_eval = cfg["evaluation"]
    n_items = int(cfg_eval[ITEMS_CFG_KEY[args.mode]])
    if args.max_items > 0:
        n_items = min(n_items, int(args.max_items))
    floor = SEED_FLOOR[args.mode]
    splits = cfg_eval["splits"]

    model, payload = load_model(args.weights)
    t0 = time.perf_counter()

    result = {
        "experiment": "aether-micro-005",
        "mode": args.mode,
        "weights": str(args.weights.relative_to(C.M005_DIR.parent)).replace("\\", "/")
        if str(args.weights).startswith(str(C.M005_DIR.parent)) else str(args.weights),
        "weights_sha256": C.sha256_file(args.weights),
        "arch": payload.get("arch"),
        "model_config": payload.get("model_config"),
        "params": C.count_params(model),
        "config_identity_sha256": payload.get("config_identity_sha256"),
        "run_identity": payload.get("run_identity"),
        "checkpoint_metadata": payload.get("metadata"),
        "n_items_per_split": n_items,
        "seed_floor": floor,
        "fixed_length_note": "fixed_* rates use the ground-truth answer length (oracle); "
                             "historical comparability only — QA capability is free_*",
    }

    for split_name, key in (("validation", "validation_bpb"), ("test", "test_bpb")):
        res = C.eval_bpb(model, C.split_corpus_bytes(split_name), seed=99)
        result[key] = res
        print(f"{split_name} BPB={res['bits_per_byte']:.4f} acc={res['next_byte_accuracy']:.4f}")

    sweep_split = "validation" if args.mode == "selection" else "test"
    result["context_sweep"] = {
        "split": sweep_split,
        **context_sweep(model, C.split_corpus_bytes(sweep_split)),
    }
    print("context sweep:", {k: round(v["bits_per_byte"], 3) for k, v in result["context_sweep"].items()
                             if isinstance(v, dict) and v.get("bits_per_byte") is not None})

    if not args.skip_language:
        result["language_samples"] = language_samples(model)
        print("language samples done; utf8 rate=",
              result["language_samples"]["utf8_strict_ok_rate"])

    raw_all: dict = {}
    if not args.skip_procedural:
        procedural = {}
        for idx, split in enumerate(splits):
            seed = floor + idx
            summ, raw = eval_split(model, split, n_items, seed)
            procedural[split] = summ
            raw_all[split] = {"seed": seed, "items": raw}
            print(f"{split}: fixed={summ['fixed_exact_rate']:.3f} "
                  f"free_exact={summ['free_exact_rate']:.3f} "
                  f"term={summ['free_termination_rate']:.3f} "
                  f"term+exact={summ['free_terminated_and_exact_rate']:.3f}")
        result["procedural"] = procedural

    result["eval_wall_seconds"] = time.perf_counter() - t0
    out_dir = args.out_dir or (C.RESULTS_DIR / "evals" / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(payload, args.weights)
    out_json = out_dir / f"{stem}.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if raw_all:
        (out_dir / f"{stem}.raw.json").write_text(
            json.dumps(raw_all, indent=2), encoding="utf-8")
    print(f"wrote {out_json} (eval wall {result['eval_wall_seconds']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
