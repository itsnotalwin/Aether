"""Formal evaluation for AETHER-M003.

For every requested checkpoint: language quality (held-out BPB/accuracy,
strict UTF-8 validity, repetition, prompt sensitivity, verbatim samples),
context utilization (fixed-target sweep, corrected repeat probe, earlier-context
counterfactual), autoregressive retrieval on three procedural splits, and
resource accounting. Baselines are fit on the training split only.

Run reuse is identity-checked: an existing result is reused only when the
checkpoint SHA-256, architecture, seed/step/budget metadata and configuration
identity all match. Mere file existence is never enough (M002 defect fix).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import canonical_sha256, sha256_file  # noqa: E402
from baselines import InterpolatedNgramModel, NgramModel, UnigramModel  # noqa: E402
from context_eval import (  # noqa: E402
    CONTEXT_LIMITS, context_sweep, earlier_context_counterfactual, repeat_probe,
)
from infer import generate_bytes, load_any_checkpoint  # noqa: E402
from models import approx_macs_per_position, count_parameters  # noqa: E402
from retrieval_eval import evaluate_retrieval  # noqa: E402
from stream_data import M003_SPLITS, default_raw_dir, load_cached_split  # noqa: E402
from text_quality import generation_stats  # noqa: E402
from train import evaluate_bytes  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
SCHEMA = "aether-m003-evaluation-v1"


def resolve_checkpoint(entry: Path) -> Path:
    if entry.is_dir():
        for name in ("best.weights.pt", "best.pt", "last.weights.pt", "last.pt"):
            if (entry / name).exists():
                return entry / name
        raise FileNotFoundError(f"no checkpoint in {entry}")
    return entry


def load_run_json(checkpoint: Path) -> dict | None:
    p = checkpoint.parent / "run.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def verify_identity(checkpoint: Path, meta: dict) -> dict:
    """Validate checkpoint identity against its run.json before evaluation.

    The checkpoint's ``config_identity_sha256`` is the canonical hash of its
    frozen ``run_identity`` subset (see checkpoints.config_identity), NOT of
    the whole run.json, which also carries runtime fields (started_at_unix,
    environment, total_steps, ...) that legitimately differ. Hashing all of
    run.json therefore never matches; extract the run_identity subset first.
    """
    run = load_run_json(checkpoint)
    if run is None:
        return {"validated": False, "reason": "run.json not found next to checkpoint"}
    run_identity = meta.get("run_identity") or {}
    subset = {k: run[k] for k in run_identity if k in run}
    subset_matches = subset == run_identity
    checks = {
        "arch": run.get("arch") == meta.get("arch"),
        "seed": run.get("seed") == meta.get("seed"),
        "model_config": run.get("model_config") == meta.get("model_config"),
        "run_identity_subset_present": subset_matches,
        "config_identity": (
            canonical_sha256(subset) == meta.get("config_identity_sha256")),
    }
    return {"validated": all(checks.values()), "checks": checks,
            "config_identity_sha256": meta.get("config_identity_sha256")}


def prompt_sensitivity(model, prompts, context_len: int, n_bytes: int = 64) -> dict:
    same_fraction = []
    examples = []
    for p in prompts:
        pb = p.encode("utf-8")
        g1 = generate_bytes(model, pb, n_bytes, greedy=True, context_len=context_len)[len(pb):]
        pb2 = pb[:-1] + bytes([(pb[-1] + 1) % 256]) if pb else b" "
        g2 = generate_bytes(model, pb2, n_bytes, greedy=True, context_len=context_len)[len(pb2):]
        same = sum(1 for a, b in zip(g1, g2) if a == b) / max(1, n_bytes)
        same_fraction.append(same)
        examples.append({"prompt": p,
                         "perturbed_last_byte_equal_continuation_fraction": same})
    return {"n_prompts": len(prompts),
            "mean_continuation_equality_under_one_byte_prompt_perturbation":
                (sum(same_fraction) / len(same_fraction)) if same_fraction else None,
            "sensitivity": (1.0 - sum(same_fraction) / len(same_fraction))
                if same_fraction else None,
            "note": "1 - fraction of first 64 greedy bytes unchanged when only the last prompt byte changes",
            "examples": examples}


def eval_checkpoint(path: Path, splits: dict[str, bytes], cfg: dict) -> dict:
    t_start = time.time()
    model, meta = load_any_checkpoint(path)
    context_len = int(cfg.get("context_len", 128))
    n_windows = int(cfg.get("eval_windows", 1024))
    prompts = list(cfg.get("prompts", []))
    out = {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256_file(path),
        "checkpoint_bytes": path.stat().st_size,
        "arch": meta["arch"],
        "parameters": count_parameters(model),
        "weight_bytes": int(sum(v.numel() * v.element_size()
                                for v in model.state_dict().values())),
        "step": meta.get("step"),
        "train_bytes": meta.get("train_bytes"),
        "seed": meta.get("seed"),
        "condition": meta.get("condition"),
        "procedural_ratio": meta.get("procedural_ratio"),
        "config_identity_sha256": meta.get("config_identity_sha256"),
        "run_identity": meta.get("run_identity"),
        "theoretical_conv_receptive_field": meta.get(
            "theoretical_conv_receptive_field"),
        "theoretical_context_positions": meta.get("theoretical_context_positions"),
        "approx_macs_per_position": approx_macs_per_position(model, context_len),
    }
    out["identity_validation"] = verify_identity(path, meta)

    out["language"] = {}
    for split_name in ("validation", "test"):
        out["language"][split_name] = evaluate_bytes(
            model, splits[split_name], context_len, max_windows=n_windows,
            seed=int(cfg.get("eval_seed", 999)))
    out["language"]["split_bytes"] = {k: len(v) for k, v in splits.items()}

    out["context"] = {
        "sweep_test": context_sweep(
            model, splits["test"],
            n_targets=int(cfg.get("context_eval_targets", 2048)),
            seed=int(cfg.get("eval_seed", 999)), limits=tuple(CONTEXT_LIMITS)),
        "repeat_probe_test": repeat_probe(
            model, splits["test"],
            n_targets=int(cfg.get("repeat_probe_targets", 1024))),
        "earlier_context_counterfactual_test": earlier_context_counterfactual(
            model, splits["test"], n_targets=256),
    }

    out["retrieval"] = evaluate_retrieval(model, cfg, context_len=context_len)

    out["generations"] = []
    for p in prompts:
        pb = p.encode("utf-8")
        gen_cfg = cfg.get("generation", {})
        max_new = int(gen_cfg.get("max_new_bytes", 300))
        greedy = generate_bytes(model, pb, max_new, greedy=True,
                                context_len=context_len)
        sampled = generate_bytes(model, pb, max_new,
                                 temperature=float(gen_cfg.get("temperature", 0.8)),
                                 top_k=int(gen_cfg.get("top_k", 40)),
                                 seed=int(gen_cfg.get("seed", 0)),
                                 context_len=context_len)
        gc, sc = greedy[len(pb):], sampled[len(pb):]
        out["generations"].append({
            "prompt": p,
            "greedy_text": gc.decode("utf-8", errors="replace"),
            "sampled_text": sc.decode("utf-8", errors="replace"),
            "greedy_stats": generation_stats(gc),
            "sampled_stats": generation_stats(sc),
        })
    out["prompt_sensitivity"] = prompt_sensitivity(model, prompts, context_len)

    t0 = time.perf_counter()
    generate_bytes(model, b"The quick brown fox jumps over the lazy dog. " * 4,
                   max_new=256, greedy=True, context_len=context_len)
    dt = time.perf_counter() - t0
    out["resources"] = {
        "inference_generated_bytes": 256,
        "inference_wall_time_s": dt,
        "inference_bytes_per_second": 256 / max(dt, 1e-9),
        "note": "single-sequence greedy CPU generation incl. Python loop",
    }
    out["eval_wall_time_s"] = time.time() - t_start
    return out


def load_splits(cache_dir: Path) -> dict[str, bytes]:
    return {
        "train": load_cached_split("train", cache_dir, doc_ids=M003_SPLITS["train"]),
        "validation": load_cached_split(
            "validation", cache_dir, doc_ids=M003_SPLITS["validation"]),
        "test": load_cached_split("test", cache_dir, doc_ids=M003_SPLITS["test"]),
        "historical_test": load_cached_split(
            "historical_test", cache_dir, doc_ids=M003_SPLITS["historical_test"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M003 evaluation")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--reuse-valid", action="store_true",
                    help="reuse an existing result only if identity+sha match")
    ap.add_argument("--language-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cache_dir = Path(args.cache_dir) if args.cache_dir else default_raw_dir()
    splits = load_splits(cache_dir)
    config_sha = sha256_file(Path(args.config))
    previous = {}
    out_path = Path(args.out)
    if args.reuse_valid and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("config_file_sha256") == config_sha and old.get("schema") == SCHEMA:
            for rec in old.get("runs", []):
                key = (rec.get("checkpoint_sha256"),
                       rec.get("config_identity_sha256"))
                if key[0] and key[1]:
                    previous[key] = rec
            print(f"reuse-valid: {len(previous)} prior records considered")

    report = {
        "schema": SCHEMA,
        "experiment": cfg.get("experiment", "aether-micro-003"),
        "config_file_sha256": config_sha,
        "context_len": int(cfg.get("context_len", 128)),
        "split_bytes": {k: len(v) for k, v in splits.items()},
        "split_documents": {k: list(v) for k, v in M003_SPLITS.items()},
        "baselines": {},
        "runs": [],
    }
    if not args.language_only:
        t0 = time.time()
        uni = UnigramModel(alpha=float(cfg["baselines"]["unigram_alpha"])).fit(splits["train"])
        bi = NgramModel(order=2, alpha=float(cfg["baselines"]["bigram_alpha"])).fit(splits["train"])
        tri = NgramModel(order=3, alpha=float(cfg["baselines"].get("trigram_alpha", 0.05))).fit(splits["train"])
        interp = InterpolatedNgramModel().fit(splits["train"])
        print(f"baselines fitted in {time.time() - t0:.1f}s")
        for name in ("validation", "test", "historical_test"):
            report["baselines"][name] = {
                "unigram": uni.evaluate_chunked(splits[name]),
                "bigram": bi.evaluate_chunked(splits[name]),
                "trigram": tri.evaluate_chunked(splits[name]),
                "interpolated_ngram": interp.evaluate_chunked(splits[name]),
            }

    for entry in args.runs:
        p = resolve_checkpoint(Path(entry))
        if not p.exists():
            print(f"WARNING: checkpoint not found, skipping: {entry}", file=sys.stderr)
            continue
        meta_probe = torch.load(p, map_location="cpu", weights_only=True)
        key = (sha256_file(p), meta_probe.get("config_identity_sha256")
               if isinstance(meta_probe, dict) else None)
        if args.reuse_valid and key in previous:
            print(f"reusing validated result: {p}")
            report["runs"].append(previous[key])
            continue
        res = eval_checkpoint(p, splits, cfg)
        report["runs"].append(res)
        ar = res["retrieval"]["eval_in_distribution"]["autoregressive"]
        print(f"{res['arch']:12s} {str(res['condition']):8s} seed={res['seed']} "
              f"val={res['language']['validation']['bits_per_byte']:.3f} "
              f"test={res['language']['test']['bits_per_byte']:.3f} "
              f"exact={ar['exact_item_rate']:.3f} "
              f"bytes={ar['per_byte_accuracy']:.3f}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"evaluation -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
