"""Evaluation for AETHER-M001: baselines + trained runs on held-out splits.

Measures validation/test loss, bits per byte, next-byte accuracy,
parameters, training time (from run summary), peak memory where available,
inference throughput, checkpoint size, and fixed-prompt generations
(preserved verbatim, including poor generations).

  py -3 src/evaluate.py --runs results/runs/m0_seed0 results/runs/m1_seed0 --out results/evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import BigramModel, UnigramModel  # noqa: E402
from data import load_split, split_hashes  # noqa: E402
from infer import generate_bytes, load_checkpoint, model_from_checkpoint  # noqa: E402
from models import count_parameters  # noqa: E402
from train import evaluate_loss  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


@torch.no_grad()
def inference_throughput(model: torch.nn.Module, context_len: int,
                         n_tokens: int = 512) -> dict:
    prompt = b"The quick brown fox jumps over the lazy dog. " * 4
    window = torch.tensor(list(prompt), dtype=torch.long).unsqueeze(0)
    # warmup
    _ = model(window)
    t0 = time.perf_counter()
    generate_bytes(model, prompt, max_new=n_tokens, greedy=True,
                   context_len=context_len)
    dt = time.perf_counter() - t0
    return {
        "generated_bytes": n_tokens,
        "wall_time_s_inference_bench": dt,
        "bytes_per_second_inference": n_tokens / max(dt, 1e-9),
        "note": "single-sequence greedy generation, CPU, this machine; "
                "wall-clock includes Python loop overhead",
    }


def evaluate_run(run_dir: Path, splits: dict[str, bytes], cfg: dict,
                 prompts: list[str]) -> dict:
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "last.pt"
    ckpt = load_checkpoint(ckpt_path)
    model = model_from_checkpoint(ckpt)
    context_len = int(cfg["context_len"])
    result: dict = {
        "run_dir": str(run_dir),
        "arch": ckpt["arch"],
        "seed": ckpt.get("seed"),
        "parameters": count_parameters(model),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_train_bytes": ckpt.get("train_bytes"),
    }
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        result["training"] = {
            "wall_time_s": s.get("wall_time_s"),
            "bytes_per_second": s.get("bytes_per_second"),
            "train_bytes_processed": s.get("train_bytes_processed_total"),
            "final_metrics": s.get("final_metrics"),
        }
    try:
        import tracemalloc
        tracemalloc.start()
        _ = model(torch.zeros(1, context_len, dtype=torch.long))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        result["peak_memory_note"] = (
            f"tracemalloc peak for one forward: {peak} bytes (Python allocations only)"
        )
    except Exception as e:  # pragma: no cover
        result["peak_memory_note"] = f"unavailable: {e}"
    result["splits"] = {}
    for name in ("validation", "test"):
        result["splits"][name] = evaluate_loss(
            model, splits[name], context_len, n_windows=256, seed=999
        )
    result["inference"] = inference_throughput(model, context_len)
    result["generations"] = []
    for p in prompts:
        greedy = generate_bytes(model, p.encode("utf-8"), max_new=200,
                                greedy=True, context_len=context_len)
        sampled = generate_bytes(model, p.encode("utf-8"), max_new=200,
                                 temperature=0.8, greedy=False, seed=0,
                                 context_len=context_len)
        result["generations"].append({
            "prompt": p,
            "greedy_continuation": greedy[len(p.encode("utf-8")):].decode("utf-8", errors="replace"),
            "sampled_continuation_t0.8_seed0": sampled[len(p.encode("utf-8")):].decode("utf-8", errors="replace"),
        })
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M001 evaluation")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    splits = {s: load_split(s, data_dir) for s in ("train", "validation", "test")}
    hashes = split_hashes(data_dir)

    report: dict = {
        "experiment": "aether-micro-001",
        "split_hashes": hashes,
        "prompts": cfg["prompts"],
        "baselines": {},
    }
    uni = UnigramModel(alpha=float(cfg["baselines"]["unigram_alpha"])).fit(splits["train"])
    bi = BigramModel(alpha=float(cfg["baselines"]["bigram_alpha"])).fit(splits["train"])
    for name in ("validation", "test"):
        report["baselines"][name] = {
            "unigram": uni.evaluate(splits[name]),
            "bigram": bi.evaluate(splits[name]),
        }
    report["runs"] = [
        evaluate_run(Path(r), splits, cfg, list(cfg["prompts"])) for r in args.runs
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "baselines": report["baselines"],
        "runs": [
            {"arch": r["arch"], "seed": r["seed"], "parameters": r["parameters"],
             "validation_bits_per_byte": r["splits"]["validation"]["bits_per_byte"],
             "test_bits_per_byte": r["splits"]["test"]["bits_per_byte"]}
            for r in report["runs"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
