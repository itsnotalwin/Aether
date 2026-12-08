"""Frozen M003 run matrix driver (pilot + main), CPU-only.

- pilot: 6 short runs (3 architectures x 2 conditions x seed 0, 500k bytes) to
  verify training stability and procedural-task integrity before the main
  matrix. Pilot runs are NOT part of the 12 main trajectories.
- main: 2 paired seeds x 3 architectures x 2 data conditions = 12 trajectories
  to 10M processed bytes, evaluated/checkpointed at 1M/5M/10M.

Completed runs are skipped only after identity/budget/milestone validation
(run.json + summary.json + metrics + weights metadata); a run whose identity
mismatches or whose budget is short is rerun from scratch.

  py -3 src/run_matrix.py --phase pilot
  py -3 src/run_matrix.py --phase main
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "src"
CONFIG = HERE / "config.json"
ARCHS = ("hybrid", "conv", "transformer")
CONDITIONS = ("natural", "mixed")
BYTES_PER_STEP = 32 * 128


def actual_milestones(milestones: list[int]) -> list[int]:
    return sorted({max(BYTES_PER_STEP, (int(m) // BYTES_PER_STEP) * BYTES_PER_STEP)
                   for m in milestones})


def expected_identity(arch: str, condition: str, seed: int,
                      milestones: list[int]) -> dict:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    import hashlib
    proc_cfg = cfg["procedural_data"]["generator_config"]
    proc_sha = hashlib.sha256(json.dumps(
        proc_cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ratio = 0.0 if condition == "natural" else float(cfg["procedural_data"]["ratio"])
    return {
        "experiment": cfg["experiment"],
        "arch": arch,
        "model_config": cfg["architectures"][arch]["model_config"],
        "context_len": int(cfg["context_len"]),
        "batch_size": int(cfg["batch_size"]),
        "seed": int(seed),
        "condition": condition,
        "procedural_ratio": ratio,
        "procedural_config_sha256": proc_sha,
        "answer_loss_weight": (1.0 if condition == "natural"
                               else float(cfg["procedural_data"]["answer_loss_weight"])),
        "milestones_train_bytes": milestones,
        "config_file_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
    }


def validate_existing(out_dir: Path, arch: str, condition: str, seed: int,
                      milestones: list[int]) -> dict:
    from audit import validate_completed_run
    req = actual_milestones(milestones)
    expected = expected_identity(arch, condition, seed, milestones)
    res = validate_completed_run(out_dir, expected, req, require_weights=True)
    if res["valid"] and res["milestones_found"] == req:
        return res
    return res


def run_one(arch: str, condition: str, seed: int, milestones: list[int],
            out: Path, phase: str) -> dict:
    cmd = [sys.executable, str(SRC / "train.py"),
           "--arch", arch, "--condition", condition, "--seed", str(seed),
           "--out", str(out), "--config", str(CONFIG),
           "--milestones", ",".join(str(m) for m in milestones),
           "--train-bytes", str(max(milestones)), "--prefer-cache"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    dt = time.time() - t0
    log = out / "train.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text((proc.stdout or "") + "\n[stderr]\n" + (proc.stderr or ""),
                   encoding="utf-8")
    rec = {"phase": phase, "arch": arch, "condition": condition, "seed": seed,
           "out": str(out.relative_to(HERE)), "returncode": proc.returncode,
           "wall_time_s": round(dt, 2),
           "tail": (proc.stdout or "")[-1200:]}
    print(json.dumps({k: rec[k] for k in ("phase", "arch", "condition", "seed",
                                          "returncode", "wall_time_s")}),
          flush=True)
    return rec


def plan(phase: str) -> list[tuple[str, str, int, list[int]]]:
    if phase == "pilot":
        return [(a, c, 0, [500000]) for a in ARCHS for c in CONDITIONS]
    return [(a, c, s, [1000000, 5000000, 10000000])
            for a in ARCHS for c in CONDITIONS for s in (0, 1)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pilot", "main", "all"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    phases = ["pilot", "main"] if args.phase == "all" else [args.phase]
    records = []
    for phase in phases:
        for arch, condition, seed, milestones in plan(phase):
            out = HERE / "results" / "runs" / f"{phase}_{arch}_{condition}_seed{seed}"
            if out.exists() and not args.force:
                val = validate_existing(out, arch, condition, seed, milestones)
                if val["valid"]:
                    print(f"skip validated complete run: {out.name}", flush=True)
                    records.append({"phase": phase, "arch": arch,
                                    "condition": condition, "seed": seed,
                                    "skipped_validated": True})
                    continue
                print(f"rerun invalid/incomplete run {out.name}: "
                      f"{val['reasons'][:3]}", flush=True)
            rec = run_one(arch, condition, seed, milestones, out, phase)
            records.append(rec)
            if rec["returncode"] != 0:
                print(f"FAILED {out.name}; stopping matrix", flush=True)
                (HERE / "results" / "compute" / f"matrix_{phase}.json").write_text(
                    json.dumps(records, indent=2), encoding="utf-8")
                return 1
    path = HERE / "results" / "compute" / f"matrix_{phases[-1]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
