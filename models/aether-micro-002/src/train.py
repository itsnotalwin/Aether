"""Training CLI for AETHER-M002.

Continuous trajectories with evaluation at frozen processed-byte milestones
(1M / 5M / 10M by default): a single run trains end-to-end to the final
milestone, evaluating validation loss at each milestone (and at a finer
cadence for the trajectory record) and saving milestone checkpoints.

Streaming is the primary data path: documents are consumed incrementally from
documented public-domain endpoints (or an offline fixture / local cache
directory) through a bounded shuffle reservoir; windows never cross document
boundaries. A cached whole-corpus mode (--cached) is retained as the M001
reproducibility control.

Reliability:
- AdamW, cosine schedule with warmup, gradient clipping, deterministic seed.
- Non-finite loss/grad-norm rejection (training aborts with a clear error).
- Atomic checkpoints carrying model/optimizer/RNG/stream-cursor/schedule
  state, full configuration identity, data provenance, and best-val history.
- Resume validates configuration identity and arch before restoring anything.
- At each milestone, a weights-only inference export is written alongside
  the training checkpoint (milestone_N.weights.pt / best.weights.pt).

  py -3 src/train.py --arch micro2 --seed 0 --out results/runs/micro2_seed0 --source fixture
  py -3 src/train.py --arch micro2 --seed 0 --out results/runs/micro2_seed0
  py -3 src/train.py --arch micro2 --seed 0 --out results/runs/micro2_seed0 --resume results/runs/micro2_seed0/last.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoints import (  # noqa: E402
    load_training_checkpoint,
    restore_training_state,
    save_inference_weights,
    save_training_checkpoint,
)
from models import build_model, count_parameters  # noqa: E402
from stream_data import (  # noqa: E402
    GUTENBERG_SOURCES,
    StreamingByteSource,
    deterministic_doc_order,
    fetch_document_stream,
    fixture_documents,
    local_document_stream,
    load_cached_split,
    sha256_hex,
)

HERE = Path(__file__).resolve().parent.parent  # models/aether-micro-002


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    torch.manual_seed(int(seed))


def lr_at(step: int, total_steps: int, base_lr: float,
          warmup_frac: float, min_frac: float) -> float:
    warm = max(1, int(total_steps * warmup_frac))
    if step < warm:
        return base_lr * (step + 1) / warm
    t = (step - warm) / max(1, total_steps - warm)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return base_lr * (min_frac + (1.0 - min_frac) * cos)


class CachedWindowSource:
    """M001-style random-window source over a cached corpus (control path)."""

    def __init__(self, corpus: bytes, batch_size: int, context_len: int, seed: int):
        if len(corpus) <= context_len + 1:
            raise ValueError("corpus too small")
        self.corpus = corpus
        self.batch_size = batch_size
        self.context_len = context_len
        self.generator = torch.Generator().manual_seed(seed)
        self.max_start = len(corpus) - context_len - 1
        self.windows_emitted = 0

    def next_batch(self):
        T = self.context_len
        starts = torch.randint(0, self.max_start + 1, (self.batch_size,),
                               generator=self.generator).tolist()
        x = torch.empty(self.batch_size, T, dtype=torch.long)
        y = torch.empty(self.batch_size, T, dtype=torch.long)
        for i, s in enumerate(starts):
            x[i] = torch.frombuffer(bytearray(self.corpus[s:s + T]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(self.corpus[s + 1:s + T + 1]), dtype=torch.uint8).long()
        self.windows_emitted += self.batch_size
        return x, y

    def state_dict(self) -> dict:
        return {"generator_state": self.generator.get_state(),
                "windows_emitted": self.windows_emitted,
                "mode": "cached"}

    def load_state_dict(self, sd: dict) -> None:
        self.generator.set_state(sd["generator_state"])
        self.windows_emitted = int(sd.get("windows_emitted", 0))

    def provenance(self) -> dict:
        return {"mode": "cached", "windows_emitted": self.windows_emitted,
                "corpus_bytes": len(self.corpus), "corpus_sha256": sha256_hex(self.corpus)}


@torch.no_grad()
def evaluate_bytes(model: torch.nn.Module, data: bytes, context_len: int,
                   max_windows: int = 512, seed: int = 999,
                   batch_size: int = 32) -> dict:
    """Fixed-window held-out evaluation over a byte string (no training)."""
    if len(data) <= context_len + 1:
        raise ValueError("evaluation data too small")
    gen = torch.Generator().manual_seed(seed)
    max_start = len(data) - context_len - 1
    model.eval()
    total_loss = total_acc = total_n = 0
    done = 0
    while done < max_windows:
        b = min(batch_size, max_windows - done)
        starts = torch.randint(0, max_start + 1, (b,), generator=gen).tolist()
        x = torch.empty(b, context_len, dtype=torch.long)
        y = torch.empty(b, context_len, dtype=torch.long)
        for i, s in enumerate(starts):
            x[i] = torch.frombuffer(bytearray(data[s:s + context_len]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(data[s + 1:s + context_len + 1]), dtype=torch.uint8).long()
        logits = model(x)
        total_loss += float(F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
        total_acc += float((logits.argmax(dim=-1) == y).sum().item())
        total_n += y.numel()
        done += b
    model.train()
    nll = total_loss / max(total_n, 1)
    return {
        "loss_nats_per_byte": nll,
        "bits_per_byte": nll / math.log(2),
        "next_byte_accuracy": total_acc / max(total_n, 1),
        "n_bytes": int(total_n),
        "n_windows": int(done),
    }


def build_source(args, cfg: dict, context_len: int, batch_size: int):
    """Construct the training window source per --source / --cached."""
    seed = int(args.seed)
    shuffle_capacity = int(cfg.get("data", {}).get("shuffle_capacity", 512))
    if args.fixture:
        docs = fixture_documents(n_docs=24, doc_bytes=65536, seed=1000 + seed)
        return StreamingByteSource(documents=docs, batch_size=batch_size,
                                   context_len=context_len, seed=seed,
                                   shuffle_capacity=shuffle_capacity), "fixture"
    if args.cached:
        corpus = load_cached_split("train", Path(args.cache_dir))
        return CachedWindowSource(corpus, batch_size, context_len, seed), "cached"
    train_ids = [d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "train"]
    order = deterministic_doc_order(train_ids, seed)
    raw_dir = Path(args.cache_dir)
    streams = []
    for doc_id in order:
        if (raw_dir / f"{doc_id}.txt").exists() and args.prefer_cache:
            streams.append(local_document_stream(doc_id, raw_dir))
        else:
            streams.append(fetch_document_stream(doc_id))
    return StreamingByteSource(doc_streams=streams, batch_size=batch_size,
                               context_len=context_len, seed=seed,
                               shuffle_capacity=shuffle_capacity), "stream"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AETHER-M002 training")
    ap.add_argument("--arch", required=True,
                    choices=["micro2", "conv_pm", "gru_pm", "transformer_pm", "micro1", "gru1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--train-bytes", type=int, default=None,
                    help="override final milestone (processed training bytes)")
    ap.add_argument("--milestones", type=str, default=None,
                    help="comma-separated milestone byte counts (default: config)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--fixture", action="store_true", help="offline deterministic fixture data")
    ap.add_argument("--cached", action="store_true", help="M001-style cached corpus control")
    ap.add_argument("--cache-dir", default=str(HERE / "data" / "raw"))
    ap.add_argument("--prefer-cache", action="store_true",
                    help="stream from local cache files when present (still incremental)")
    ap.add_argument("--stop-after-steps", type=int, default=None,
                    help="stop after N additional steps and save last.pt (resume tests)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--validation-documents", type=str, default=None,
                    help="comma-separated validation doc ids for eval (default: config validation split)")
    args = ap.parse_args(argv)

    torch.set_num_threads(int(args.threads))
    cfg = load_config(Path(args.config))
    arch_cfg = cfg["architectures"][args.arch]
    model_cfg = dict(arch_cfg.get("model_config", {}))
    context_len = int(cfg.get("context_len", 128))
    batch_size = int(cfg.get("batch_size", 32))
    milestones = ([int(x) for x in args.milestones.split(",")] if args.milestones
                  else [int(x) for x in cfg.get("milestones_train_bytes", [1000000, 5000000, 10000000])])
    if args.train_bytes is not None:
        milestones = [m for m in milestones if m <= args.train_bytes] or [args.train_bytes]
        if milestones[-1] != args.train_bytes:
            milestones.append(int(args.train_bytes))
    final_bytes_target = int(milestones[-1])
    bytes_per_step = batch_size * context_len
    steps_total = max(1, final_bytes_target // bytes_per_step)
    milestone_steps = sorted({max(1, min(steps_total, m // bytes_per_step)) for m in milestones})

    opt_cfg = cfg["optimizer"]
    sched_cfg = cfg["schedule"]

    source, source_mode = build_source(args, cfg, context_len, batch_size)

    # Validation bytes (evaluation only; never trained on).
    if args.fixture:
        val_corpus = fixture_documents(n_docs=2, doc_bytes=32768, seed=4242)[0]
    elif args.cached or args.prefer_cache:
        val_corpus = load_cached_split("validation", Path(args.cache_dir))
    else:
        val_ids = [d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "validation"]
        parts = []
        for doc_id in val_ids:
            p = Path(args.cache_dir) / f"{doc_id}.txt"
            if p.exists():
                from stream_data import extract_gutenberg_body
                parts.append(extract_gutenberg_body(p.read_bytes()))
            else:
                st = fetch_document_stream(doc_id)
                parts.append(b"".join(st))
        val_corpus = b"\n\n".join(parts)

    run_identity = {
        "experiment": cfg.get("experiment", "aether-micro-002"),
        "arch": args.arch,
        "model_config": model_cfg,
        "context_len": context_len,
        "batch_size": batch_size,
        "seed": int(args.seed),
        "optimizer": opt_cfg,
        "schedule": sched_cfg,
        "grad_clip": float(cfg.get("grad_clip", 1.0)),
        "milestones_train_bytes": milestones,
        "source_mode": source_mode,
        "train_documents": sorted(d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "train"),
        "validation_documents": sorted(d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "validation"),
        "test_documents": sorted(d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "test"),
        "shuffle_capacity": int(cfg.get("data", {}).get("shuffle_capacity", 512)),
    }

    set_seed(int(args.seed))
    model = build_model(args.arch, model_cfg)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg["betas"]), eps=float(opt_cfg["eps"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    start_step = 0
    metrics: dict = {}
    best_val_bpb = float("inf")
    milestone_records: dict = {}
    if args.resume:
        payload = load_training_checkpoint(Path(args.resume), expected_identity=run_identity,
                                           expected_arch=args.arch)
        restore_training_state(payload, model, optimizer)
        cursor = payload.get("stream_cursor") or {}
        if hasattr(source, "load_state_dict") and cursor:
            source.load_state_dict(cursor)
        start_step = int(payload["step"])
        metrics = dict(payload.get("metrics", {}))
        best_val_bpb = float(payload.get("best_val_bits_per_byte", float("inf")))
        milestone_records = dict(metrics.get("milestones", {}))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_record = {
        **run_identity,
        "parameters": n_params,
        "bytes_per_step": bytes_per_step,
        "total_steps": steps_total,
        "milestone_steps": milestone_steps,
        "config_path": str(Path(args.config).resolve()),
        "fixture": bool(args.fixture),
        "cached_control": bool(args.cached),
        "resume_from_step": start_step,
        "val_sha256": sha256_hex(val_corpus),
        "val_bytes": len(val_corpus),
        "started_at_unix": time.time(),
    }
    (out_dir / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    end_step = steps_total
    if args.stop_after_steps is not None:
        end_step = min(steps_total, start_step + int(args.stop_after_steps))

    eval_every_steps = max(1, int(cfg.get("eval_every_train_bytes", 500000)) // bytes_per_step)
    milestone_set = set(milestone_steps)
    clip = float(cfg.get("grad_clip", 1.0))

    def scheduler_state(step: int) -> dict:
        return {
            "step": int(step),
            "total_steps": int(steps_total),
            "base_lr": float(opt_cfg["lr"]),
            "warmup_fraction": float(sched_cfg["warmup_fraction"]),
            "min_lr_fraction": float(sched_cfg["min_lr_fraction"]),
            "milestones_train_bytes": milestones,
        }

    def save_all(step: int, train_bytes: int, tag: str | None, *, write_best: bool) -> dict:
        prov = source.provenance() if hasattr(source, "provenance") else {}
        hashes = {}
        hashes["last"] = save_training_checkpoint(
            out_dir / "last.pt", model=model, optimizer=optimizer, arch=args.arch,
            model_config=model_cfg, run_identity=run_identity, step=step,
            train_bytes=train_bytes, seed=int(args.seed),
            stream_cursor=source.state_dict() if hasattr(source, "state_dict") else None,
            metrics=metrics, best_val_bits_per_byte=best_val_bpb,
            scheduler_state=scheduler_state(step), data_provenance=prov,
        )
        hashes["inference"] = save_inference_weights(
            out_dir / "last.weights.pt", model=model, arch=args.arch,
            model_config=model_cfg,
            metadata={"step": int(step), "train_bytes": int(train_bytes),
                      "parameters": int(n_params), "seed": int(args.seed),
                      "metrics": metrics},
        )
        if tag:
            hashes["milestone"] = save_training_checkpoint(
                out_dir / f"milestone_{tag}.pt", model=model, optimizer=optimizer,
                arch=args.arch, model_config=model_cfg, run_identity=run_identity,
                step=step, train_bytes=train_bytes, seed=int(args.seed),
                stream_cursor=source.state_dict() if hasattr(source, "state_dict") else None,
                metrics=metrics, best_val_bits_per_byte=best_val_bpb,
                scheduler_state=scheduler_state(step), data_provenance=prov,
            )
            hashes["milestone_weights"] = save_inference_weights(
                out_dir / f"milestone_{tag}.weights.pt", model=model, arch=args.arch,
                model_config=model_cfg,
                metadata={"step": int(step), "train_bytes": int(train_bytes),
                          "parameters": int(n_params), "seed": int(args.seed),
                          "metrics": metrics},
            )
        if write_best:
            hashes["best"] = save_training_checkpoint(
                out_dir / "best.pt", model=model, optimizer=optimizer, arch=args.arch,
                model_config=model_cfg, run_identity=run_identity, step=step,
                train_bytes=train_bytes, seed=int(args.seed),
                stream_cursor=source.state_dict() if hasattr(source, "state_dict") else None,
                metrics=metrics, best_val_bits_per_byte=best_val_bpb,
                scheduler_state=scheduler_state(step), data_provenance=prov,
            )
            hashes["best_weights"] = save_inference_weights(
                out_dir / "best.weights.pt", model=model, arch=args.arch,
                model_config=model_cfg,
                metadata={"step": int(step), "train_bytes": int(train_bytes),
                          "parameters": int(n_params), "seed": int(args.seed),
                          "metrics": metrics},
            )
        return hashes

    model.train()
    t0 = time.time()
    last_train_loss = None
    mode = "a" if args.resume else "w"
    with open(out_dir / "metrics.jsonl", mode, encoding="utf-8") as mf:
        for step in range(start_step, end_step):
            lr = lr_at(step, steps_total, float(opt_cfg["lr"]),
                       float(sched_cfg["warmup_fraction"]),
                       float(sched_cfg["min_lr_fraction"]))
            for g in optimizer.param_groups:
                g["lr"] = lr
            try:
                x, y = source.next_batch()
            except StopIteration:
                # Stream exhausted before budget: rebuild a fresh epoch over the
                # same ordered document list (cursor records the restart).
                source, source_mode = build_source(args, cfg, context_len, batch_size)
                run_record["epochs_completed"] = int(run_record.get("epochs_completed", 0)) + 1
                x, y = source.next_batch()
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
            last_train_loss = float(loss.item())
            processed = (step + 1) * bytes_per_step
            rec = {"step": step + 1, "train_bytes": processed, "lr": lr,
                   "train_loss": last_train_loss, "grad_norm": float(gn.item()),
                   "elapsed_s": time.time() - t0}
            is_milestone = (step + 1) in milestone_set
            if (step + 1) % eval_every_steps == 0 or is_milestone:
                val = evaluate_bytes(model, val_corpus, context_len,
                                     max_windows=int(cfg.get("validation_windows", 256)))
                rec["val_loss_nats_per_byte"] = val["loss_nats_per_byte"]
                rec["val_bits_per_byte"] = val["bits_per_byte"]
                rec["val_next_byte_accuracy"] = val["next_byte_accuracy"]
                improved = val["bits_per_byte"] < best_val_bpb
                if improved:
                    best_val_bpb = val["bits_per_byte"]
                tag = str(processed) if is_milestone else None
                if is_milestone:
                    milestone_records[str(processed)] = {
                        "step": step + 1, "train_bytes": processed,
                        "val_bits_per_byte": val["bits_per_byte"],
                        "val_loss_nats_per_byte": val["loss_nats_per_byte"],
                        "val_next_byte_accuracy": val["next_byte_accuracy"],
                    }
                metrics = {
                    "val_bits_per_byte": val["bits_per_byte"],
                    "val_loss_nats_per_byte": val["loss_nats_per_byte"],
                    "val_next_byte_accuracy": val["next_byte_accuracy"],
                    "step": step + 1, "train_bytes": processed,
                    "train_loss": last_train_loss,
                    "best_val_bits_per_byte": best_val_bpb,
                    "milestones": milestone_records,
                }
                hashes = save_all(step + 1, processed, tag, write_best=improved)
                rec["checkpoint_sha256"] = hashes.get("last")
                if tag:
                    rec["milestone_checkpoint_sha256"] = hashes.get("milestone")
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
    end_bytes = end_step * bytes_per_step
    save_all(end_step, end_bytes, None, write_best=False)
    elapsed = time.time() - t0
    summary = {
        **run_record,
        "final_metrics": metrics,
        "milestones": milestone_records,
        "best_val_bits_per_byte": best_val_bpb,
        "completed_steps_this_invocation": max(0, end_step - start_step),
        "train_bytes_processed_total": end_bytes,
        "wall_time_s": elapsed,
        "bytes_per_second": max(0, end_step - start_step) * bytes_per_step / max(elapsed, 1e-9),
        "last_train_loss": last_train_loss,
        "early_stop": bool(args.stop_after_steps is not None and end_step < steps_total),
        "data_provenance": source.provenance() if hasattr(source, "provenance") else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_dir), "arch": args.arch, "seed": int(args.seed),
                      "parameters": n_params, "steps": steps_total,
                      "final": metrics, "wall_time_s": elapsed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
