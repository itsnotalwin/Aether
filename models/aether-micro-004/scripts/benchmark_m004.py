"""M004 throughput benchmark: time the real continuation training loop.

Run BEFORE any trajectory starts. Times: natural batch fetch + weighted loss
+ backward + optimizer step (condition A path) and procedural batch fetch +
loss (condition B/C path), at the frozen batch size, on this machine.
Writes results/compute/benchmark.json with measured B/s and the frozen
wall-clock cap implied by the 6-trajectory budget (with margin), which is
then copied into config.json compute_accounting before training begins.
"""
from __future__ import annotations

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
import models as M  # noqa: E402
import procedural_m003_frozen as pf  # noqa: E402
import procedural_m004 as p4  # noqa: E402
import stream_data_m004 as sd  # noqa: E402
from mixed_source import MixedByteSource  # noqa: E402


def make_natural_source(seed: int, batch_size: int = C.BATCH_SIZE):
    doc_ids = C.split_doc_ids("train")
    streams = [sd.local_document_stream(d, C.RAW_DIR) for d in doc_ids]
    return sd.StreamingByteSource(doc_streams=streams, batch_size=batch_size,
                                  context_len=C.CONTEXT_LEN, seed=seed,
                                  shuffle_capacity=512)


def weighted_step(model, opt, x, y, weight):
    logits = model(x)
    loss = (F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1), reduction="none")
            * weight.reshape(-1)).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def main() -> int:
    torch.set_num_threads(C.load_config()["continuation"]["threads"])
    cfg = C.load_config()
    cont = cfg["continuation"]
    print(f"torch {torch.__version__} threads={torch.get_num_threads()} "
          f"cuda_available={torch.cuda.is_available()}")
    print(f"cpu_count(os)={__import__('os').cpu_count()}")

    model = C.build_hybrid()
    print(f"params={C.count_params(model)} (frozen target 333312)")
    assert C.count_params(model) == 333312

    opt = torch.optim.AdamW(model.parameters(), lr=cont["optimizer_continuation"]["lr"],
                            weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    for p in opt.param_groups:
        p["lr"] = C.lr_at_step(10, C.TOTAL_STEPS)

    n_steps = 30
    # Condition A path: natural batches only.
    nat = make_natural_source(seed=910000)
    mixed_a = MixedByteSource(nat, pf.ProceduralBatchSource(
        seed=9207919, batch_size=C.BATCH_SIZE, answer_loss_weight=20.0),
        ratio=0.0, seed=910100, batch_size=C.BATCH_SIZE, context_len=C.CONTEXT_LEN)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        x, y, w, _mode = mixed_a.next_batch()
        weighted_step(model, opt, x, y, w)
    dt_a = time.perf_counter() - t0
    bps_a = n_steps * C.BYTES_PER_STEP / dt_a
    print(f"A-path: {n_steps} steps in {dt_a:.2f}s -> {bps_a:,.0f} B/s "
          f"({dt_a / n_steps:.3f} s/step)")

    # Condition B path: frozen procedural source at ratio 0.15 (forced proc
    # batches measured separately; mixture overhead is negligible).
    proc_b = pf.ProceduralBatchSource(seed=9207919, batch_size=C.BATCH_SIZE,
                                      answer_loss_weight=20.0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        x, y, w = proc_b.next_batch()
        weighted_step(model, opt, x, y, w)
    dt_b = time.perf_counter() - t0
    bps_b = n_steps * C.BYTES_PER_STEP / dt_b
    print(f"B-path: {n_steps} steps in {dt_b:.2f}s -> {bps_b:,.0f} B/s "
          f"({dt_b / n_steps:.3f} s/step)")

    # Condition C path: curriculum source (stage 1 at step 0).
    proc_c = p4.CurriculumBatchSource(seed=930000, batch_size=C.BATCH_SIZE,
                                      total_steps=C.TOTAL_STEPS,
                                      answer_loss_weight=20.0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        x, y, w = proc_c.next_batch()
        weighted_step(model, opt, x, y, w)
    dt_c = time.perf_counter() - t0
    bps_c = n_steps * C.BYTES_PER_STEP / dt_c
    print(f"C-path: {n_steps} steps in {dt_c:.2f}s -> {bps_c:,.0f} B/s "
          f"({dt_c / n_steps:.3f} s/step)")

    # Mixed-trajectory expected rate: 0.85*A + 0.15*B/C fetch cost is bounded
    # by the slower path; use min over paths as the conservative rate.
    conservative = min(bps_a, bps_b, bps_c)
    per_traj_s = C.TOTAL_STEPS * C.BYTES_PER_STEP / conservative
    total_s = per_traj_s * 6
    # Frozen wall-clock cap: 1.5x headroom over the conservative estimate.
    cap_s = total_s * 1.5
    rec = {
        "recorded_on": "2026-12-09",
        "torch_version": torch.__version__,
        "threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()),
        "os_cpu_count": __import__("os").cpu_count(),
        "params": C.count_params(model),
        "batch_size": C.BATCH_SIZE,
        "bytes_per_step": C.BYTES_PER_STEP,
        "steps_per_trajectory": C.TOTAL_STEPS,
        "timed_steps_per_path": n_steps,
        "a_path_bytes_per_s": bps_a,
        "b_path_bytes_per_s": bps_b,
        "c_path_bytes_per_s": bps_c,
        "conservative_bytes_per_s": conservative,
        "est_seconds_per_trajectory_at_conservative_rate": per_traj_s,
        "est_seconds_total_6_trajectories": total_s,
        "frozen_wall_clock_cap_seconds": cap_s,
        "frozen_wall_clock_cap_hours": cap_s / 3600.0,
        "cap_rule": "1.5x headroom over conservative (min-path) estimate; "
                    "no automatic budget increase after unfavorable results",
        "note": "Benchmark times the real loop (natural/procedural fetch + "
                "weighted cross-entropy + backward + AdamW step). Eval and "
                "checkpoint overhead are inside the 1.5x cap margin.",
    }
    out = C.RESULTS_DIR / "compute" / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"benchmark -> {out}")
    print(f"conservative {conservative:,.0f} B/s; per-traj ~{per_traj_s/60:.1f} min; "
          f"6-traj ~{total_s/3600:.2f} h; cap {cap_s/3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
