"""AETHER-M005 factorial continuation trainer (2x2: diversity x EOA).

One trajectory = (parent seed, condition A/B/C/D):
  A original recipe, no EOA | B diversified, no EOA
  C original + EOA          | D diversified + EOA

Paired seeds (frozen, config.json): natural = 950000 + parent*1000 and
mixture = natural + 100, identical across conditions within a parent;
procedural seeds come from procedural_m005.make_procedural_source
(original 970000+parent*1000, diversified 980000+parent*1000), paired
across the EOA factor.

Exact resume: the latest milestone training checkpoint (model + optimizer
+ RNG + MixedByteSource cursor) is loaded after identity validation and
training continues at the checkpoint step with a resume-marker line in
train_metrics.jsonl — completed steps are never duplicated. A completed
trajectory (step == TOTAL_STEPS) refuses to restart.

Wall-clock cap (PROTOCOL.md S7): config.budget.wall_clock_cap_seconds,
frozen by benchmark_m005.py BEFORE substantive training. Cumulative wall
seconds persist across resumes (progress record in the run dir), so the
cap cannot be reset by restarting; on breach the trainer stops, preserves
partial evidence, and writes status=wall_clock_cap_exceeded.

Usage:
  py -3 scripts/train_m005.py --parent-seed 0 --condition A
  py -3 scripts/train_m005.py --parent-seed 1 --condition D --max-steps 5 \
      --out-dir results/runs/smoke_...   (smoke tests only)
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
import torch.nn.functional as F  # noqa: E402

import common_m005 as C  # noqa: E402
import checkpoints_m005 as ckpt  # noqa: E402
import procedural_m005 as p5  # noqa: E402
import procedural_m003_frozen as pf  # noqa: E402
import stream_data_m005 as sd  # noqa: E402
from mixed_source import MixedByteSource  # noqa: E402

EVAL_EVERY_STEPS = 122  # ~500k bytes, matches M004 cadence


def paired_seeds(parent_seed: int) -> tuple[int, int]:
    """Frozen paired natural/mixture seeds (identical across A-D)."""
    natural = 950000 + int(parent_seed) * 1000
    return natural, natural + 100


def make_natural_source(seed: int, batch_size: int = C.BATCH_SIZE):
    doc_ids = C.split_doc_ids("train")
    streams = [sd.local_document_stream(d, C.RAW_DIR) for d in doc_ids]
    return sd.StreamingByteSource(doc_streams=streams, batch_size=batch_size,
                                  context_len=C.CONTEXT_LEN, seed=seed,
                                  shuffle_capacity=512)


def run_identity(parent_seed: int, condition: str, parent_sha: str,
                 config_doc: dict) -> dict:
    opt = config_doc["optimizer_continuation"]
    sched = opt["schedule"]
    natural_seed, mixture_seed = paired_seeds(parent_seed)
    proc = p5.make_procedural_source(condition, parent_seed, C.BATCH_SIZE)
    return {
        "experiment": "aether-micro-005",
        "run": f"cont_{condition}_seed{parent_seed}",
        "arch": "hybrid",
        "model_config": C.model_config_dict(),
        "parent_seed": int(parent_seed),
        "parent_weights_sha256": parent_sha,
        "parent_prior_processed_bytes": config_doc["parents"][f"seed{parent_seed}"]["prior_processed_bytes"],
        "condition": condition,
        "diversity": config_doc["factorial"]["conditions"][condition]["diversity"],
        "eoa": bool(config_doc["factorial"]["conditions"][condition]["eoa"]),
        "procedural_ratio": C.RATIO,
        "answer_loss_weight": C.ANSWER_WEIGHT,
        "natural_seed": natural_seed,
        "mixture_seed": mixture_seed,
        "procedural_seed": proc.seed,
        "procedural_kind": proc.kind,
        "optimizer": opt["name"],
        "lr": opt["lr"],
        "weight_decay": opt["weight_decay"],
        "betas": opt["betas"],
        "eps": opt["eps"],
        "schedule": sched,
        "grad_clip": opt["grad_clip"],
        "threads": opt["threads"],
        "batch_size": C.BATCH_SIZE,
        "context_len": C.CONTEXT_LEN,
        "total_steps": C.TOTAL_STEPS,
        "bytes_per_step": C.BYTES_PER_STEP,
        "additional_bytes_budget": config_doc["budget"]["additional_processed_bytes_per_trajectory"],
        "prior_processed_bytes": config_doc["parents"][f"seed{parent_seed}"]["prior_processed_bytes"],
        "eoa_byte": C.EOA_BYTE,
        "base_commit": config_doc["base_commit"],
        "branch": config_doc["branch"],
        "wall_clock_cap_seconds": config_doc["budget"].get("wall_clock_cap_seconds"),
        "frozen_config_eoa_note": "EOA=0x00 supervised only in conditions C/D",
    }


def _read_progress(run_dir: Path) -> float:
    p = run_dir / "progress.json"
    if p.is_file():
        try:
            return float(json.loads(p.read_text(encoding="utf-8")).get("cumulative_wall_seconds", 0.0))
        except Exception:
            return 0.0
    return 0.0


def _write_progress(run_dir: Path, *, cumulative: float, step: int, status: str) -> None:
    (run_dir / "progress.json").write_text(json.dumps({
        "cumulative_wall_seconds": cumulative, "step": step, "status": status,
    }, indent=2), encoding="utf-8")


def _latest_milestone_checkpoint(run_dir: Path) -> Path | None:
    cands = sorted(run_dir.glob("milestone_*.pt"))
    cands = [c for c in cands if not c.name.endswith(".weights.pt")]
    return cands[-1] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-seed", type=int, required=True, choices=(0, 1))
    ap.add_argument("--condition", required=True, choices=C.CONDITIONS)
    ap.add_argument("--max-steps", type=int, default=C.TOTAL_STEPS,
                    help="stop after this many total steps (smoke/partial runs)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="override run dir (smoke tests); default results/runs/<run>")
    ap.add_argument("--eval-every-steps", type=int, default=EVAL_EVERY_STEPS)
    ap.add_argument("--seed-everything", type=int, default=None)
    ap.add_argument("--fresh", action="store_true",
                    help="start from parent weights even if a checkpoint exists "
                         "(only for throwaway smoke dirs)")
    ap.add_argument("--ignore-wall-cap", action="store_true",
                    help="smoke tests only: disable the frozen wall cap")
    args = ap.parse_args()

    cfg = C.load_config()
    opt_cfg = cfg["optimizer_continuation"]
    cap = cfg["budget"].get("wall_clock_cap_seconds")
    if cap is None and not args.ignore_wall_cap:
        raise SystemExit("wall_clock_cap_seconds is not frozen yet; run benchmark_m005.py first "
                         "(or pass --ignore-wall-cap for a throwaway smoke probe)")
    total_steps = min(int(args.max_steps), C.TOTAL_STEPS)

    if args.seed_everything is not None:
        torch.manual_seed(int(args.seed_everything))
    torch.set_num_threads(int(opt_cfg["threads"]))

    parent_path = C.parent_weights_path(args.parent_seed)
    parent_sha = C.sha256_file(parent_path)
    run_id = run_identity(args.parent_seed, args.condition, parent_sha, cfg)
    ident_sha = ckpt.config_identity(run_id)
    print(f"run {run_id['run']} parent_sha={parent_sha[:16]} ident={ident_sha[:16]} "
          f"steps={total_steps} cap={cap}")

    run_dir = args.out_dir or (C.RESULTS_DIR / "runs" / run_id["run"])
    run_dir.mkdir(parents=True, exist_ok=True)

    model = C.build_hybrid()
    payload = torch.load(parent_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    n_params = C.count_params(model)
    assert n_params == 333312, n_params
    print(f"parent loaded strict, params={n_params}")

    opt = torch.optim.AdamW(
        model.parameters(), lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
        betas=(float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1])),
        eps=float(opt_cfg["eps"]))

    val_data = C.split_corpus_bytes("validation")
    print(f"validation corpus: {len(val_data)} bytes")

    nat = make_natural_source(seed=run_id["natural_seed"])
    proc = p5.make_procedural_source(args.condition, args.parent_seed, C.BATCH_SIZE)
    mix = MixedByteSource(nat, proc, ratio=C.RATIO, seed=run_id["mixture_seed"],
                          batch_size=C.BATCH_SIZE, context_len=C.CONTEXT_LEN)

    provenance = {
        "manifest": "models/aether-micro-005/data/manifest.json",
        "train_docs": C.split_doc_ids("train"),
        "validation_docs": C.split_doc_ids("validation"),
        "parent_weights": str(parent_path.relative_to(M005_DIR.parent)).replace("\\", "/"),
        "parent_weights_sha256": parent_sha,
        "eoa_byte": C.EOA_BYTE,
        "note": "validation/test documents never enter training streams",
    }

    # ---- exact resume (identity-validated) -------------------------------
    step = 0
    best_val = float("inf")
    milestones: dict[int, dict] = {}
    # Rehydrate milestone manifest from any existing summary (resume).
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            milestones = {int(k): v for k, v in old.get("milestones", {}).items()}
            if old.get("best_val_bits_per_byte") is not None:
                best_val = float(old["best_val_bits_per_byte"])
        except Exception:
            pass
    resumed = False
    resume_marker = None
    if not args.fresh:
        ckpt_path = run_dir / "latest.pt"
        if not ckpt_path.is_file():
            ckpt_path = _latest_milestone_checkpoint(run_dir)
        if ckpt_path is not None and ckpt_path.is_file():
            payload_ck = ckpt.load_training_checkpoint(
                ckpt_path, expected_identity=run_id, expected_arch="hybrid")
            step = int(payload_ck["step"])
            if step >= C.TOTAL_STEPS:
                raise SystemExit(
                    f"{run_id['run']} already complete at step {step}; refusing to restart "
                    "(delete the run dir only as a deliberate, recorded rerun)")
            ckpt.restore_training_state(payload_ck, model, opt)
            mix.load_state_dict(payload_ck["stream_cursor"])
            best_val = float(payload_ck.get("best_val_bits_per_byte", best_val))
            resumed = True
            resume_marker = {"step": step, "checkpoint": ckpt_path.name,
                             "checkpoint_sha256": C.sha256_file(ckpt_path)}
            print(f"resumed at step {step} from {ckpt_path.name}")

    cumulative_wall = _read_progress(run_dir)
    t_start = time.perf_counter()
    interrupted = False
    cap_exceeded = False
    history: list[dict] = []

    log_path = run_dir / "train_metrics.jsonl"
    log_f = open(log_path, "a", encoding="utf-8")
    if resumed:
        log_f.write(json.dumps({"event": "resume", **resume_marker}) + "\n")
        log_f.flush()

    def _save_milestone(step_now: int, lr_now: float) -> dict:
        mbytes = step_now * C.BYTES_PER_STEP
        res = C.eval_bpb(model, val_data, seed=1234)
        val = float(res["bits_per_byte"])
        meta = {
            "step": step_now,
            "continued_bytes": mbytes,
            "prior_processed_bytes": run_id["prior_processed_bytes"],
            "total_processed_bytes": run_id["prior_processed_bytes"] + mbytes,
            "condition": args.condition,
            "parent_seed": args.parent_seed,
            "val_bits_per_byte": val,
            "val_next_byte_accuracy": float(res["next_byte_accuracy"]),
        }
        wpath = run_dir / f"milestone_{mbytes}.weights.pt"
        sha = ckpt.save_inference_weights(
            wpath, model=model, arch="hybrid",
            model_config=C.model_config_dict(), run_identity=run_id, metadata=meta)
        tpath = run_dir / f"milestone_{mbytes}.pt"
        tsha = ckpt.save_training_checkpoint(
            tpath, model=model, optimizer=opt, arch="hybrid",
            model_config=C.model_config_dict(), run_identity=run_id,
            step=step_now, train_bytes=mbytes, seed=args.parent_seed,
            stream_cursor=mix.state_dict(), metrics=meta,
            best_val_bits_per_byte=min(best_val, val),
            scheduler_state={"lr": lr_now, "step": step_now},
            data_provenance=provenance)
        # Rolling latest-training pointer for exact resume between milestones.
        latest = run_dir / "latest.pt"
        latest.write_bytes(tpath.read_bytes())
        entry = {
            "continued_bytes": mbytes,
            "weights_path": wpath.name, "weights_sha256": sha,
            "training_path": tpath.name, "training_sha256": tsha,
            "val_bits_per_byte": val,
            "val_next_byte_accuracy": float(res["next_byte_accuracy"]),
        }
        print(f"milestone step={step_now} bytes={mbytes} weights_sha={sha[:16]} val_bpb={val:.4f}")
        return entry

    try:
        while step < total_steps:
            if cap is not None and not args.ignore_wall_cap:
                if cumulative_wall + (time.perf_counter() - t_start) > float(cap):
                    cap_exceeded = True
                    print(f"wall-clock cap exceeded ({cap}s); stopping with partial evidence")
                    break
            lr = C.lr_at_step(step, C.TOTAL_STEPS, base_lr=float(opt_cfg["lr"]),
                              warmup_fraction=float(opt_cfg["schedule"]["warmup_fraction"]),
                              min_lr_fraction=float(opt_cfg["schedule"]["min_lr_fraction"]))
            for g in opt.param_groups:
                g["lr"] = lr
            try:
                x, y, w, mode = mix.next_batch()
            except StopIteration:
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
                                                         float(opt_cfg["grad_clip"])).item())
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

            if step % max(1, int(args.eval_every_steps)) == 0 or step in C.MILESTONE_STEPS:
                res = C.eval_bpb(model, val_data, seed=1234)
                val = float(res["bits_per_byte"])
                best_val = min(best_val, val)
                print(f"step {step} bytes={step*C.BYTES_PER_STEP} loss={float(loss.item()):.4f} "
                      f"val_bpb={val:.4f} acc={res['next_byte_accuracy']:.4f} "
                      f"elapsed={time.perf_counter()-t_start:.1f}s")

            if step in C.MILESTONE_STEPS or step == total_steps:
                entry = _save_milestone(step, lr)
                best_val = min(best_val, float(entry["val_bits_per_byte"]))
                milestones[step] = entry
    except KeyboardInterrupt:
        interrupted = True
        print("interrupted by user; preserving partial run as failed evidence")
    finally:
        log_f.close()

    wall = time.perf_counter() - t_start
    cumulative_wall += wall
    if cap_exceeded:
        status = "wall_clock_cap_exceeded"
    elif interrupted:
        status = "interrupted"
    elif step >= C.TOTAL_STEPS:
        status = "complete"
    else:
        status = "partial_smoke"
    _write_progress(run_dir, cumulative=cumulative_wall, step=step, status=status)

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
        "prior_processed_bytes": run_id["prior_processed_bytes"],
        "total_processed_bytes": run_id["prior_processed_bytes"] + step * C.BYTES_PER_STEP,
        "wall_seconds": wall,
        "cumulative_wall_seconds": cumulative_wall,
        "wall_clock_cap_seconds": cap,
        "bytes_per_second": (step * C.BYTES_PER_STEP / wall) if wall > 0 else 0.0,
        "interrupted": interrupted,
        "resumed": resumed,
        "resume_marker": resume_marker,
        "best_val_bits_per_byte": best_val if best_val != float("inf") else None,
        "milestones": {str(k): v for k, v in milestones.items()},
        "provenance": provenance,
        "mixture": prov,
        "final_train_loss": history[-1]["loss"] if history else None,
        "status": status,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary -> {run_dir / 'summary.json'} wall={wall:.1f}s cumulative={cumulative_wall:.1f}s "
          f"status={status} best_val={summary['best_val_bits_per_byte']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
