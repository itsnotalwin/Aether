"""End-to-end throughput benchmark freezing the M005 wall-clock cap.

Times the conservative path the real trajectories pay (PROTOCOL.md S7):
train steps + periodic validation evals + milestone saves (inference
weights + training checkpoint) + per-step JSONL writes, on the parent
seed-0 checkpoint with the mixed (0.15 procedural) stream. The frozen cap
is 1.5x the projected 8-trajectory total. Writes
results/compute/benchmark.json and config budget.wall_clock_cap_seconds.

This is the correction to the M004 failure mode (raw-B/s forecast from a
bare train loop omitted validation/saves/logging and was overrun 2.2x).

Usage: py -3 scripts/benchmark_m005.py [--steps 60] [--parent-seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
M005_DIR = HERE.parent
SRC_DIR = M005_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import common_m005 as C  # noqa: E402
import checkpoints_m005 as ckpt  # noqa: E402
import procedural_m005 as p5  # noqa: E402
import stream_data_m005 as sd  # noqa: E402
from mixed_source import MixedByteSource  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--parent-seed", type=int, default=0)
    ap.add_argument("--condition", default="D", choices=C.CONDITIONS)
    args = ap.parse_args()

    cfg = C.load_config()
    torch.set_num_threads(int(cfg["optimizer_continuation"]["threads"]))
    parent_path = C.parent_weights_path(args.parent_seed)
    parent_sha = C.sha256_file(parent_path)

    model = C.build_hybrid()
    payload = torch.load(parent_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    assert C.count_params(model) == 333312
    opt = torch.optim.AdamW(model.parameters(), lr=0.00075, weight_decay=0.01,
                            betas=(0.9, 0.999), eps=1e-8)
    for temp in (model.parameters(),):
        pass
    val_data = C.split_corpus_bytes("validation")

    natural_seed = 950000 + args.parent_seed * 1000
    streams = [sd.local_document_stream(d, C.RAW_DIR)
               for d in C.split_doc_ids("train")]
    nat = sd.StreamingByteSource(doc_streams=streams, batch_size=C.BATCH_SIZE,
                                 context_len=C.CONTEXT_LEN, seed=natural_seed,
                                 shuffle_capacity=512)
    proc = p5.make_procedural_source(args.condition, args.parent_seed, C.BATCH_SIZE)
    mix = MixedByteSource(nat, proc, ratio=C.RATIO, seed=natural_seed + 100,
                          batch_size=C.BATCH_SIZE, context_len=C.CONTEXT_LEN)

    run_id = {"experiment": "aether-micro-005-benchmark", "run": "benchmark",
              "parent_seed": args.parent_seed, "parent_weights_sha256": parent_sha,
              "condition": args.condition}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="m005_bench_") as td:
        logp = Path(td) / "train_metrics.jsonl"
        n_val = 0
        n_save = 0
        with open(logp, "a", encoding="utf-8") as logf:
            for step in range(1, args.steps + 1):
                x, y, w, mode = mix.next_batch()
                logits = model(x)
                loss = (F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                        y.reshape(-1), reduction="none")
                        * w.reshape(-1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                logf.write(json.dumps({
                    "step": step, "train_bytes": step * C.BYTES_PER_STEP,
                    "loss": float(loss.item()), "mode": mode}) + "\n")
                logf.flush()
                if step % 122 == 0 or step == args.steps:
                    C.eval_bpb(model, val_data, seed=1234)
                    n_val += 1
                if step == args.steps:
                    meta = {"step": step, "continued_bytes": step * C.BYTES_PER_STEP,
                            "benchmark": True}
                    ckpt.save_inference_weights(
                        Path(td) / "milestone.weights.pt", model=model, arch="hybrid",
                        model_config=C.model_config_dict(), run_identity=run_id,
                        metadata=meta)
                    ckpt.save_training_checkpoint(
                        Path(td) / "milestone.pt", model=model, optimizer=opt,
                        arch="hybrid", model_config=C.model_config_dict(),
                        run_identity=run_id, step=step,
                        train_bytes=step * C.BYTES_PER_STEP, seed=args.parent_seed,
                        stream_cursor=mix.state_dict(), metrics=meta,
                        best_val_bits_per_byte=None, scheduler_state={"lr": 0.00075},
                        data_provenance={})
                    n_save += 1
            logf.flush()
    wall = time.perf_counter() - t0
    bytes_done = args.steps * C.BYTES_PER_STEP
    seconds_per_step = wall / args.steps
    per_trajectory = seconds_per_step * C.TOTAL_STEPS
    total_8 = per_trajectory * 8
    cap = 1.5 * total_8

    bench = {
        "experiment": "aether-micro-005-benchmark",
        "parent_seed": args.parent_seed,
        "parent_weights_sha256": parent_sha,
        "condition": args.condition,
        "steps_timed": args.steps,
        "bytes_per_step": C.BYTES_PER_STEP,
        "wall_seconds": wall,
        "bytes_per_second_end_to_end": bytes_done / wall,
        "seconds_per_step_end_to_end": seconds_per_step,
        "validation_evals_timed": n_val,
        "milestone_saves_timed": n_save,
        "projected_seconds_per_trajectory": per_trajectory,
        "projected_seconds_8_trajectories": total_8,
        "frozen_cap_multiplier": 1.5,
        "frozen_wall_clock_cap_seconds": cap,
        "note": ("end-to-end: train steps + validation evals + milestone saves "
                 "+ JSONL; cap = 1.5 x projected 8-trajectory total (PROTOCOL S7)"),
        "machine_threads": int(cfg["optimizer_continuation"]["threads"]),
    }
    out = C.RESULTS_DIR / "compute" / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    cfg_path = M005_DIR / "config.json"
    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    doc["budget"]["wall_clock_cap_seconds"] = cap
    cfg_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))
    print(f"frozen wall_clock_cap_seconds={cap:.1f} in config.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
