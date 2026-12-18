"""Training CLI for AETHER-M001 (M0 GRU baseline / M1 AETHER-Micro).

Causal next-byte cross-entropy, AdamW, cosine LR with warmup, gradient
clipping, deterministic seeding, checkpoint save/resume, periodic
validation evaluation, non-finite-loss detection. Bounded CPU/memory:
corpus held as bytes, one batch materialized per step.

  py -3 src/train.py --arch micro --seed 0 --train-bytes 1000000 --out results/runs/m1_seed0
  py -3 src/train.py --arch micro --seed 0 --out results/runs/m1_seed0 --resume results/runs/m1_seed0/last.pt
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ByteWindowSampler, fixture_corpus, load_split, sha256_hex  # noqa: E402
from models import build_model, count_parameters  # noqa: E402

HERE = Path(__file__).resolve().parent.parent  # models/aether-micro


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def lr_at(step: int, total_steps: int, base_lr: float,
          warmup_frac: float, min_frac: float) -> float:
    warm = max(1, int(total_steps * warmup_frac))
    if step < warm:
        return base_lr * (step + 1) / warm
    t = (step - warm) / max(1, total_steps - warm)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return base_lr * (min_frac + (1.0 - min_frac) * cos)


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, corpus: bytes, context_len: int,
                  n_windows: int = 64, seed: int = 999) -> dict:
    """Mean loss / BPB / accuracy over fixed seeded windows of a split."""
    sampler = ByteWindowSampler(corpus, batch_size=32, context_len=context_len, seed=seed)
    model.eval()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    for _ in range(max(1, n_windows // 32)):
        x, y = sampler.next_batch()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        acc = (logits.argmax(dim=-1) == y).sum().item()
        total_loss += float(loss.item())
        total_acc += float(acc)
        total_n += y.numel()
    model.train()
    nll = total_loss / total_n
    return {
        "loss_nats_per_byte": nll,
        "bits_per_byte": nll / math.log(2),
        "next_byte_accuracy": total_acc / total_n,
        "n_bytes": total_n,
    }


def save_checkpoint(path: Path, model: torch.nn.Module, arch: str,
                    model_cfg: dict, step: int, train_bytes: int, seed: int,
                    sampler: ByteWindowSampler, metrics: dict,
                    optimizer: torch.optim.Optimizer | None = None) -> str:
    payload = {
        "arch": arch,
        "model_config": model_cfg,
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "train_bytes": train_bytes,
        "seed": seed,
        "sampler_state": sampler.state_dict(),
        "rng_state": torch.get_rng_state(),
        "metrics": metrics,
    }
    torch.save(payload, path)
    return sha256_hex(Path(path).read_bytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M001 training")
    ap.add_argument("--arch", required=True, choices=["gru", "micro"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-bytes", type=int, default=None,
                    help="processed-training-byte budget (default: config)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--fixture", action="store_true",
                    help="train on deterministic offline fixture (tests/smoke)")
    ap.add_argument("--stop-after-steps", type=int, default=None,
                    help="stop after N additional steps and save last.pt "
                         "(resume-testing / staged runs; LR schedule still "
                         "spans the full --train-bytes budget)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    cfg = load_config(Path(args.config))
    model_cfg = cfg["m0_gru"] if args.arch == "gru" else cfg["m1_micro"]
    context_len = int(cfg["context_len"])
    batch_size = int(cfg["batch_size"])
    budget = args.train_bytes if args.train_bytes is not None else int(cfg["train_bytes_budget"])
    steps_total = max(1, budget // (batch_size * context_len))
    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["schedule"]

    data_dir = Path(args.data_dir)
    if args.fixture:
        train_corpus = fixture_corpus(65536, seed=42)
        val_corpus = fixture_corpus(8192, seed=43)
    else:
        train_corpus = load_split("train", data_dir)
        val_corpus = load_split("validation", data_dir)

    set_seed(args.seed)
    model = build_model(args.arch, model_cfg)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg["betas"]), eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    sampler = ByteWindowSampler(train_corpus, batch_size, context_len, seed=args.seed)

    start_step, start_bytes = 0, 0
    metrics: dict = {}
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("arch") != args.arch:
            raise ValueError(f"resume arch mismatch: {ckpt.get('arch')} != {args.arch}")
        model.load_state_dict(ckpt["state_dict"])
        if ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        sampler.load_state_dict(ckpt["sampler_state"])
        torch.set_rng_state(ckpt["rng_state"])
        start_step = int(ckpt["step"])
        start_bytes = int(ckpt["train_bytes"])
        metrics = dict(ckpt.get("metrics", {}))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    eval_every = max(1, int(cfg["eval_every_train_bytes"]) // (batch_size * context_len))
    clip = float(cfg["grad_clip"])

    run_record = {
        "arch": args.arch, "seed": args.seed, "model_config": model_cfg,
        "parameters": n_params, "context_len": context_len,
        "batch_size": batch_size, "train_bytes_budget": budget,
        "total_steps": steps_total,
        "train_corpus_sha256": sha256_hex(train_corpus),
        "train_corpus_bytes": len(train_corpus),
        "val_corpus_sha256": sha256_hex(val_corpus),
        "config_path": str(Path(args.config).resolve()),
        "fixture": bool(args.fixture),
        "resume_from_step": start_step,
        "started_at_unix": time.time(),
    }
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(run_record, f, indent=2)

    end_step = steps_total
    if args.stop_after_steps is not None:
        end_step = min(steps_total, start_step + int(args.stop_after_steps))

    model.train()
    t0 = time.time()
    peak_loss: list[float] = []
    best_val = metrics.get("val_bits_per_byte", float("inf"))
    mode = "a" if args.resume else "w"
    with open(metrics_path, mode, encoding="utf-8") as mf:
        for step in range(start_step, end_step):
            lr = lr_at(step, steps_total, float(opt_cfg["lr"]),
                       float(sched_cfg["warmup_fraction"]), float(sched_cfg["min_lr_fraction"]))
            for g in optimizer.param_groups:
                g["lr"] = lr
            x, y = sampler.next_batch()
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if not torch.isfinite(gn):
                raise RuntimeError(f"non-finite grad norm at step {step}")
            optimizer.step()
            train_bytes_processed = (step + 1) * batch_size * context_len
            rec = {
                "step": step + 1,
                "train_bytes": train_bytes_processed,
                "lr": lr, "train_loss": float(loss.item()),
                "grad_norm": float(gn.item()),
                "elapsed_s": time.time() - t0,
            }
            if (step + 1) % eval_every == 0 or step + 1 == steps_total:
                val = evaluate_loss(model, val_corpus, context_len)
                rec["val_loss_nats_per_byte"] = val["loss_nats_per_byte"]
                rec["val_bits_per_byte"] = val["bits_per_byte"]
                rec["val_next_byte_accuracy"] = val["next_byte_accuracy"]
                metrics.update({
                    "val_bits_per_byte": val["bits_per_byte"],
                    "val_loss_nats_per_byte": val["loss_nats_per_byte"],
                    "val_next_byte_accuracy": val["next_byte_accuracy"],
                    "step": step + 1, "train_bytes": train_bytes_processed,
                    "train_loss": float(loss.item()),
                })
                sha = save_checkpoint(out_dir / "last.pt", model, args.arch,
                                      model_cfg, step + 1, train_bytes_processed,
                                      args.seed, sampler, metrics, optimizer)
                rec["checkpoint_sha256"] = sha
                if val["bits_per_byte"] < best_val:
                    best_val = val["bits_per_byte"]
                    save_checkpoint(out_dir / "best.pt", model, args.arch,
                                    model_cfg, step + 1, train_bytes_processed,
                                    args.seed, sampler, metrics, optimizer)
            peak_loss.append(float(loss.item()))
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
    # Always leave a resumable last.pt at loop end (covers early stop).
    end_bytes = end_step * batch_size * context_len
    save_checkpoint(out_dir / "last.pt", model, args.arch, model_cfg,
                    end_step, end_bytes, args.seed, sampler, metrics, optimizer)
    elapsed = time.time() - t0
    summary = {
        **run_record,
        "final_metrics": metrics,
        "completed_steps_this_invocation": max(0, end_step - start_step),
        "train_bytes_processed_total": end_step * batch_size * context_len,
        "wall_time_s": elapsed,
        "bytes_per_second": max(0, end_step - start_step) * batch_size * context_len / max(elapsed, 1e-9),
        "last_train_loss": peak_loss[-1] if peak_loss else None,
        "early_stop": bool(args.stop_after_steps is not None and end_step < steps_total),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"out": str(out_dir), "arch": args.arch, "seed": args.seed,
                      "parameters": n_params, "steps": steps_total,
                      "final": metrics, "wall_time_s": elapsed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
