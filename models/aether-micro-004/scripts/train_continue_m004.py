"""AETHER-M004 continuation training driver.

Trains ONE trajectory: (parent seed, condition) for 20M additional processed
bytes (4,882 steps) from the verified M003 parent weights, with a FRESH
AdamW optimizer and the frozen cosine continuation schedule. Saves training
checkpoints + inference exports at every milestone (+1M/+5M/+10M/+20M),
per-step metrics (JSONL), periodic validation BPB, and a run summary.

Usage (repo root):
  py -3 models/aether-micro-004/scripts/train_continue_m004.py \
      --parent-seed 0 --condition A [--max-steps 50 --out-dir <tmp>]

Conditions:
  A  natural only (ratio 0.0)
  B  natural + M003 frozen procedural (ratio 0.15, weight 20x, no EOA)
  C  natural + M004 curriculum procedural (ratio 0.15, weight 20x, EOA answers)

The natural stream is the M004 broadened train corpus (manifest train split,
bounded-memory streaming). Validation BPB uses the fresh M004 validation
split only (selection evidence). Final test seeds are never touched here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
sys.path.insert(0, str(M004_DIR / "src"))

import common_m004 as C  # noqa: E402
import checkpoints_m004 as ckpt  # noqa: E402
import procedural_m003_frozen as pf  # noqa: E402
import procedural_m004 as p4  # noqa: E402
import stream_data_m004 as sd  # noqa: E402
from mixed_source import MixedByteSource  # noqa: E402

EVAL_EVERY_BYTES = 500_000


def make_natural_source(seed: int, batch_size: int = C.BATCH_SIZE):
    doc_ids = C.split_doc_ids("train")
    streams = [sd.local_document_stream(d, C.RAW_DIR) for d in doc_ids]
    return sd.StreamingByteSource(doc_streams=streams, batch_size=batch_size,
                                  context_len=C.CONTEXT_LEN, seed=seed,
                                  shuffle_capacity=512)


def make_procedural(condition: str, parent_seed: int):
    if condition == "B":
        return pf.ProceduralBatchSource(
            seed=C.procedural_seed(parent_seed, "B"), batch_size=C.BATCH_SIZE,
            answer_loss_weight=C.ANSWER_WEIGHT)
    if condition == "C":
        return p4.CurriculumBatchSource(
            seed=C.procedural_seed(parent_seed, "C"), batch_size=C.BATCH_SIZE,
            total_steps=C.TOTAL_STEPS, answer_loss_weight=C.ANSWER_WEIGHT)
    raise ValueError(condition)


def run_identity(parent_seed: int, condition: str, parent_sha: str,
                 config_doc: dict) -> dict:
    cont = config_doc["continuation"]
    return {
        "experiment": "aether-micro-004",
        "run": f"cont_{condition}_seed{parent_seed}",
        "arch": "hybrid",
        "model_config": C.model_config_dict(),
        "parent_seed": int(parent_seed),
        "parent_weights_sha256": parent_sha,
        "parent_prior_processed_bytes": cont["prior_processed_bytes"],
        "condition": condition,
        "procedural_ratio": 0.0 if condition == "A" else C.RATIO,
        "answer_loss_weight": C.ANSWER_WEIGHT,
        "natural_seed": C.natural_seed(parent_seed, condition),
        "mixture_seed": C.mixture_seed(parent_seed, condition),
        "procedural_seed": (C.procedural_seed(parent_seed, condition)
                            if condition in ("B", "C") else None),
        "optimizer": cont["optimizer_continuation"]["name"],
        "lr": cont["optimizer_continuation"]["lr"],
        "weight_decay": cont["optimizer_continuation"]["weight_decay"],
        "betas": cont["optimizer_continuation"]["betas"],
        "eps": cont["optimizer_continuation"]["eps"],
        "schedule": cont["schedule"],
        "grad_clip": cont["grad_clip"],
        "threads": cont["threads"],
        "batch_size": C.BATCH_SIZE,
        "context_len": C.CONTEXT_LEN,
        "total_steps": C.TOTAL_STEPS,
        "bytes_per_step": C.BYTES_PER_STEP,
        "additional_bytes_budget": cont["budget"]["additional_processed_bytes_per_trajectory"],
        "prior_processed_bytes": cont["prior_processed_bytes"],
        "eoa_byte": C.EOA_BYTE,
        "base_commit": config_doc["base_commit"],
        "branch": config_doc["branch"],
        "frozen_config_eoa_note": "EOA=0x00 present only in condition C answers",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-seed", type=int, required=True, choices=(0, 1))
    ap.add_argument("--condition", required=True, choices=("A", "B", "C"))
    ap.add_argument("--max-steps", type=int, default=C.TOTAL_STEPS)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="override run dir (smoke tests); default results/runs/<run>")
    ap.add_argument("--eval-every-steps", type=int, default=122,
                    help="validation BPB cadence in steps (122 = 500k bytes)")
    ap.add_argument("--seed-everything", type=int, default=None)
    args = ap.parse_args()

    cfg = C.load_config()
    cont = cfg["continuation"]
    ratio = 0.0 if args.condition == "A" else C.RATIO
    total_steps = min(int(args.max_steps), C.TOTAL_STEPS)

    if args.seed_everything is not None:
        torch.manual_seed(int(args.seed_everything))
    torch.set_num_threads(int(cont["threads"]))

    parent_path = C.parent_weights_path(args.parent_seed)
    parent_sha = C.sha256_file(parent_path)
    run_id = run_identity(args.parent_seed, args.condition, parent_sha, cfg)
    ident_sha = ckpt.config_identity(run_id)
    print(f"run {run_id['run']} parent_sha={parent_sha[:16]} ident={ident_sha[:16]} "
          f"ratio={ratio} steps={total_steps}")

    model = C.build_hybrid()
    payload = torch.load(parent_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    n_params = C.count_params(model)
    assert n_params == 333312, n_params
    print(f"parent loaded strict, params={n_params}")

    opt_cfg = cont["optimizer_continuation"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        betas=(float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1])),
        eps=float(opt_cfg["eps"]))

    # Fresh validation corpus (selection evidence only).
    val_data = C.split_corpus_bytes("validation")
    print(f"validation corpus: {len(val_data)} bytes")

    nat = make_natural_source(seed=run_id["natural_seed"])
    proc = make_procedural(args.condition, args.parent_seed) if ratio > 0 else None
    if proc is None:
        # Condition A still needs a procedural object for MixedByteSource;
        # ratio 0.0 means it is never drawn. Use a dummy frozen source.
        proc = pf.ProceduralBatchSource(seed=1, batch_size=C.BATCH_SIZE,
                                        answer_loss_weight=C.ANSWER_WEIGHT)
    mix = MixedByteSource(nat, proc, ratio=ratio, seed=run_id["mixture_seed"],
                          batch_size=C.BATCH_SIZE, context_len=C.CONTEXT_LEN)

    run_dir = args.out_dir or (C.RESULTS_DIR / "runs" / run_id["run"])
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_metrics.jsonl"
    provenance = {
        "manifest": "models/aether-micro-004/data/manifest.json",
        "train_docs": C.split_doc_ids("train"),
        "validation_docs": C.split_doc_ids("validation"),
        "parent_weights": str(parent_path.relative_to(M004_DIR.parent)).replace("\\", "/"),
        "parent_weights_sha256": parent_sha,
        "eoa_byte": C.EOA_BYTE,
        "note": "validation/test documents never enter training streams",
    }

    milestones: dict[int, dict] = {}
    best_val = float("inf")
    history: list[dict] = []
    t_start = time.perf_counter()
    step = 0
    interrupted = False
    log_f = open(log_path, "a", encoding="utf-8")
    try:
        while step < total_steps:
            # Cosine LR for this (0-based) step.
            lr = C.lr_at_step(step, C.TOTAL_STEPS, base_lr=float(opt_cfg["lr"]))
            for g in opt.param_groups:
                g["lr"] = lr
            try:
                x, y, w, mode = mix.next_batch()
            except StopIteration:
                # Natural epoch exhausted: rebuild a fresh epoch with the
                # next epoch seed (documented in MixedByteSource). Preserve
                # procedural RNG/counters via with_fresh_natural.
                epoch_seed = run_id["natural_seed"] + 7919 * (mix.epochs_completed + 1)
                nat = make_natural_source(seed=epoch_seed)
                mix = mix.with_fresh_natural(nat)
                print(f"natural epoch rollover at step {step} (epoch seed {epoch_seed})")
                x, y, w, mode = mix.next_batch()
            logits = model(x)
            loss = (F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                    y.reshape(-1), reduction="none")
                    * w.reshape(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                         cont["grad_clip"]).item())
            opt.step()
            step += 1
            rec = {
                "step": step,
                "train_bytes": step * C.BYTES_PER_STEP,
                "loss": float(loss.item()),
                "lr": lr,
                "grad_norm": gnorm,
                "mode": mode,
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            history.append(rec)

            # Periodic validation (selection evidence only).
            if step % max(1, int(args.eval_every_steps)) == 0 or step in C.MILESTONE_STEPS:
                res = C.eval_bpb(model, val_data, seed=1234)
                val = float(res["bits_per_byte"])
                best_val = min(best_val, val)
                print(f"step {step} bytes={step*C.BYTES_PER_STEP} loss={float(loss.item()):.4f} "
                      f"val_bpb={val:.4f} acc={res['next_byte_accuracy']:.4f} "
                      f"elapsed={time.perf_counter()-t_start:.1f}s")

            # Milestone checkpoint (inference export + training checkpoint).
            if step in C.MILESTONE_STEPS or step == total_steps:
                mbytes = step * C.BYTES_PER_STEP
                res = C.eval_bpb(model, val_data, seed=1234)
                val = float(res["bits_per_byte"])
                best_val = min(best_val, val)
                meta = {
                    "step": step,
                    "continued_bytes": mbytes,
                    "prior_processed_bytes": cont["prior_processed_bytes"],
                    "total_processed_bytes": cont["prior_processed_bytes"] + mbytes,
                    "condition": args.condition,
                    "parent_seed": args.parent_seed,
                    "val_bits_per_byte": val,
                    "val_next_byte_accuracy": float(res["next_byte_accuracy"]),
                }
                wpath = run_dir / f"milestone_{mbytes}.weights.pt"
                sha = ckpt.save_inference_weights(
                    wpath, model=model, arch="hybrid",
                    model_config=C.model_config_dict(), run_identity=run_id,
                    metadata=meta)
                tpath = run_dir / f"milestone_{mbytes}.pt"
                tsha = ckpt.save_training_checkpoint(
                    tpath, model=model, optimizer=opt, arch="hybrid",
                    model_config=C.model_config_dict(), run_identity=run_id,
                    step=step, train_bytes=mbytes, seed=args.parent_seed,
                    stream_cursor=mix.state_dict(), metrics=meta,
                    best_val_bits_per_byte=best_val,
                    scheduler_state={"lr": lr, "step": step},
                    data_provenance=provenance)
                milestones[step] = {
                    "continued_bytes": mbytes,
                    "weights_path": wpath.name, "weights_sha256": sha,
                    "training_path": tpath.name, "training_sha256": tsha,
                    "val_bits_per_byte": val,
                    "val_next_byte_accuracy": float(res["next_byte_accuracy"]),
                }
                print(f"milestone step={step} bytes={mbytes} weights_sha={sha[:16]} "
                      f"val_bpb={val:.4f}")
    except KeyboardInterrupt:
        interrupted = True
        print("interrupted by user; preserving partial run as failed evidence")
    finally:
        log_f.close()

    wall = time.perf_counter() - t_start
    prov = mix.provenance()
    summary = {
        "run": run_id["run"],
        "run_identity": run_id,
        "config_identity_sha256": ident_sha,
        "parent_seed": args.parent_seed,
        "parent_weights_sha256": parent_sha,
        "condition": args.condition,
        "arch": "hybrid",
        "params": n_params,
        "steps_completed": step,
        "total_steps_planned": C.TOTAL_STEPS,
        "continued_bytes": step * C.BYTES_PER_STEP,
        "prior_processed_bytes": cont["prior_processed_bytes"],
        "total_processed_bytes": cont["prior_processed_bytes"] + step * C.BYTES_PER_STEP,
        "wall_seconds": wall,
        "bytes_per_second": (step * C.BYTES_PER_STEP / wall) if wall > 0 else 0.0,
        "interrupted": interrupted,
        "best_val_bits_per_byte": best_val if best_val != float("inf") else None,
        "milestones": {str(k): v for k, v in milestones.items()},
        "provenance": provenance,
        "mixture": prov,
        "final_train_loss": history[-1]["loss"] if history else None,
        "status": ("interrupted" if interrupted else
                   ("complete" if step >= C.TOTAL_STEPS else "partial_smoke")),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary -> {run_dir / 'summary.json'} wall={wall:.1f}s "
          f"status={summary['status']} best_val={summary['best_val_bits_per_byte']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
