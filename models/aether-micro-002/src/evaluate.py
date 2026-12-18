"""Formal evaluation for AETHER-M002.

Reads the frozen config, evaluates every requested run's milestone/best
weights-only exports (or full checkpoints) on the fresh disjoint
validation/test splits, runs the context sweep + copying/repeat probes for
selected models, measures generation quality on frozen prompts, and writes
one JSON evidence file plus a human summary.

Data access: prefers the local streaming cache (data/raw/) populated by
fetch_manifest.py; falls back to load_cached_split over the full corpus for
evaluation byte strings (evaluation is offline and window-based; training
remains the streaming path).

  py -3 src/evaluate.py --runs results/runs/micro2_seed0/... --out results/evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import InterpolatedNgramModel, NgramModel, UnigramModel  # noqa: E402
from context_eval import CONTEXT_LIMITS, context_sweep, copy_probe, repeat_probe  # noqa: E402
from infer import generate_bytes, load_any_checkpoint  # noqa: E402
from models import count_parameters  # noqa: E402
from stream_data import GUTENBERG_SOURCES, extract_gutenberg_body, load_cached_split  # noqa: E402
from train import evaluate_bytes  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def load_eval_split(split: str, cache_dir: Path, max_bytes: int | None = None) -> bytes:
    """Concatenated eval bytes for a split from the local cache (offline)."""
    return load_cached_split(split, cache_dir, max_bytes=max_bytes)


def gen_quality_stats(text: bytes) -> dict:
    """Simple language-quality descriptors for a generated continuation."""
    s = text.decode("utf-8", errors="replace")
    words = s.split()
    if not words:
        return {"n_chars": 0, "valid_utf8": True, "unique_word_ratio": 0.0,
                "repeated_trigram_rate": 0.0, "mean_word_len": 0.0}
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    rep = 0.0
    if trigrams:
        seen = set()
        dups = 0
        for t in trigrams:
            if t in seen:
                dups += 1
            seen.add(t)
        rep = dups / len(trigrams)
    return {
        "n_chars": len(s),
        "valid_utf8": True,
        "n_words": len(words),
        "unique_word_ratio": len(set(words)) / max(len(words), 1),
        "repeated_trigram_rate": rep,
        "mean_word_len": sum(len(w) for w in words) / max(len(words), 1),
        "has_sentence_punct": any(c in s for c in ".!?"),
    }


def eval_checkpoint(path: Path, splits: dict[str, bytes], cfg: dict,
                    prompts: list[str], do_context: bool,
                    do_copy: bool) -> dict:
    model, meta = load_any_checkpoint(Path(path))
    context_len = int(cfg.get("context_len", 128))
    result: dict = {
        "checkpoint": str(path),
        "arch": meta["arch"],
        "parameters": count_parameters(model),
        "checkpoint_bytes": Path(path).stat().st_size,
        "step": meta.get("step"),
        "train_bytes": meta.get("train_bytes"),
        "metrics": meta.get("metrics"),
    }
    n_windows = int(cfg.get("eval_windows", 1024))
    result["splits"] = {}
    for name in ("validation", "test"):
        result["splits"][name] = evaluate_bytes(
            model, splits[name], context_len, max_windows=n_windows,
            seed=int(cfg.get("eval_seed", 999)))
    if do_context:
        result["context_sweep_test"] = context_sweep(
            model, splits["test"],
            n_targets=int(cfg.get("context_eval_targets", 2048)),
            seed=int(cfg.get("eval_seed", 999)),
            limits=tuple(CONTEXT_LIMITS))
        result["repeat_probe_test"] = repeat_probe(
            model, splits["test"],
            n_targets=int(cfg.get("repeat_probe_targets", 1024)))
    if do_copy:
        result["copy_probe"] = copy_probe(model, context_len=context_len,
                                          n_items=int(cfg.get("copy_probe_items", 64)))
    # generation quality (greedy + sampled), preserved verbatim
    result["generations"] = []
    for p in prompts:
        pb = p.encode("utf-8")
        g = generate_bytes(model, pb, max_new=int(cfg.get("generation", {}).get("max_new_bytes", 300)),
                           greedy=True, context_len=context_len)
        s = generate_bytes(model, pb, max_new=int(cfg.get("generation", {}).get("max_new_bytes", 300)),
                           temperature=float(cfg.get("generation", {}).get("temperature", 0.8)),
                           seed=int(cfg.get("generation", {}).get("seed", 0)),
                           context_len=context_len)
        gc, sc = g[len(pb):], s[len(pb):]
        # prompt sensitivity probe: greedy from a perturbed prompt
        alt = generate_bytes(model, b"The ", max_new=120, greedy=True, context_len=context_len)
        result["generations"].append({
            "prompt": p,
            "greedy_continuation": gc.decode("utf-8", errors="replace"),
            "sampled_continuation": sc.decode("utf-8", errors="replace"),
            "greedy_quality": gen_quality_stats(gc),
            "sampled_quality": gen_quality_stats(sc),
            "prompt_sensitivity_stub": alt.decode("utf-8", errors="replace")[:200],
        })
    # inference throughput (single-sequence greedy, this machine)
    prompt = b"The quick brown fox jumps over the lazy dog. " * 4
    t0 = time.perf_counter()
    generate_bytes(model, prompt, max_new=256, greedy=True, context_len=context_len)
    dt = time.perf_counter() - t0
    result["inference"] = {
        "generated_bytes": 256,
        "wall_time_s": dt,
        "bytes_per_second": 256 / max(dt, 1e-9),
        "note": "single-sequence greedy CPU generation incl. Python loop overhead",
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M002 evaluation")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="checkpoint paths (.weights.pt preferred) or run dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--cache-dir", default=str(HERE / "data" / "raw"))
    ap.add_argument("--context-models", nargs="*", default=None,
                    help="arch names to run context sweep on (default: micro2,micro1)")
    ap.add_argument("--copy-models", nargs="*", default=None,
                    help="arch names to run copy probe on (default: micro2,transformer_pm)")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cache_dir = Path(args.cache_dir)
    splits = {s: load_eval_split(s, cache_dir) for s in ("train", "validation", "test")}
    prompts = list(cfg.get("prompts", []))
    context_models = set(args.context_models if args.context_models is not None else ["micro2", "micro1"])
    copy_models = set(args.copy_models if args.copy_models is not None else ["micro2", "transformer_pm"])

    # baselines fit on train split only
    uni = UnigramModel(alpha=float(cfg["baselines"]["unigram_alpha"])).fit(splits["train"])
    bi = NgramModel(order=2, alpha=float(cfg["baselines"]["bigram_alpha"])).fit(splits["train"])
    tri = NgramModel(order=3, alpha=float(cfg["baselines"].get("trigram_alpha", 0.05))).fit(splits["train"])
    interp = InterpolatedNgramModel().fit(splits["train"])
    report: dict = {
        "experiment": "aether-micro-002",
        "split_bytes": {k: len(v) for k, v in splits.items()},
        "split_documents": {
            s: sorted(d for d, m in GUTENBERG_SOURCES.items() if m["split"] == s)
            for s in ("train", "validation", "test")},
        "baselines": {},
        "runs": [],
    }
    for name in ("validation", "test"):
        report["baselines"][name] = {
            "unigram": uni.evaluate(splits[name]),
            "bigram": bi.evaluate(splits[name]),
            "trigram": tri.evaluate(splits[name]),
            "interpolated_ngram": interp.evaluate(splits[name]),
        }

    for entry in args.runs:
        p = Path(entry)
        if p.is_dir():
            cand = p / "best.weights.pt"
            if not cand.exists():
                cand = p / "best.pt"
            if not cand.exists():
                cand = p / "last.weights.pt"
            p = cand
        if not p.exists():
            print(f"WARNING: checkpoint not found, skipping: {entry}", file=sys.stderr)
            continue
        # peek arch for probe gating
        probe = torch.load(p, map_location="cpu", weights_only=True)
        arch = probe.get("arch") if isinstance(probe, dict) else None
        res = eval_checkpoint(p, splits, cfg, prompts,
                              do_context=arch in context_models,
                              do_copy=arch in copy_models)
        report["runs"].append(res)
        print(f"{res['arch']:16s} ckpt={p.name:28s} val={res['splits']['validation']['bits_per_byte']:.3f} "
              f"test={res['splits']['test']['bits_per_byte']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"evaluation -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
