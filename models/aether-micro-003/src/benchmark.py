"""Throughput benchmark used to freeze the M003 compute budget.

Measures CPU training throughput (forward+backward+AdamW step, batch=32,
context=128) for the three primary architectures, plus single-sequence greedy
inference throughput and process working set. Results are written to
results/compute/benchmark.json and quoted in config.json; the training budget
is frozen from these measurements BEFORE substantive training.
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import ARCH_CONFIGS, PRIMARY_ARCHS, build_model, count_parameters  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
BATCH = 32
CTX = 128
THREADS = 4


def working_set_mb() -> float | None:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = PMC()
        counters.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(counters), counters.cb)
        return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        return None


def bench_train(arch: str, steps: int = 20, warmup: int = 5) -> dict:
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    model = build_model(arch, ARCH_CONFIGS[arch])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator().manual_seed(0)
    t0 = None
    for i in range(warmup + steps):
        x = torch.randint(0, 256, (BATCH, CTX), generator=gen)
        y = torch.randint(0, 256, (BATCH, CTX), generator=gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i == warmup - 1:
            t0 = time.perf_counter()
    dt = time.perf_counter() - t0
    processed = steps * BATCH * CTX
    return {"arch": arch, "parameters": count_parameters(model),
            "steps": steps, "batch_size": BATCH, "context_len": CTX,
            "threads": THREADS, "wall_time_s": round(dt, 3),
            "train_bytes_per_second": round(processed / dt, 1),
            "ms_per_step": round(1000 * dt / steps, 1)}


@torch.no_grad()
def bench_infer(arch: str, new_bytes: int = 64) -> dict:
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    model = build_model(arch, ARCH_CONFIGS[arch]).eval()
    prompt = [32] * 32
    t0 = time.perf_counter()
    for _ in range(new_bytes):
        ids = torch.tensor([prompt[-CTX:]], dtype=torch.long)
        nxt = int(model(ids)[0, -1].argmax().item())
        prompt.append(nxt)
    dt = time.perf_counter() - t0
    return {"arch": arch, "generated_bytes": new_bytes,
            "wall_time_s": round(dt, 3),
            "bytes_per_second": round(new_bytes / dt, 2)}


def main() -> int:
    out = {"batch_size": BATCH, "context_len": CTX, "threads": THREADS,
           "warmup_steps": 5, "measured_steps": 20,
           "training": [], "inference": [],
           "peak_working_set_mb": working_set_mb()}
    for arch in PRIMARY_ARCHS:
        tr = bench_train(arch)
        inf = bench_infer(arch)
        out["training"].append(tr)
        out["inference"].append(inf)
        print(json.dumps(tr), json.dumps(inf))
    by_arch = {r["arch"]: r["train_bytes_per_second"] for r in out["training"]}
    slowest = min(by_arch.values())
    seconds_12_runs = 12 * 10_000_000 / slowest
    out["budget"] = {
        "slowest_train_bytes_per_second": slowest,
        "estimated_seconds_12_runs_10m_each": round(seconds_12_runs, 1),
        "estimated_minutes_12_runs_10m_each": round(seconds_12_runs / 60, 1),
        "frozen_total_processed_bytes": 12 * 10_000_000,
        "frozen_total_training_wall_clock_target_s": 7200,
        "note": ("Budget frozen before main training: 12 trajectories x 10M "
                 "processed bytes, CPU only, no automatic budget increase."),
    }
    HERE.joinpath("results", "compute").mkdir(parents=True, exist_ok=True)
    path = HERE / "results" / "compute" / "benchmark.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["budget"], indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
