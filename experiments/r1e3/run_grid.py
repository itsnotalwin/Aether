"""R1.E3 exploratory grid driver. Runs (kind, task, seed) and writes one JSON per run.

Usage: python run_grid.py [--steps N] [--seeds 0,1,2,3,4] [--kinds ...] [--tasks ...]
Resumable: skips runs whose output JSON already exists.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
PY = sys.executable

ALL_KINDS = ["learned", "learned_soft", "fixed", "random", "scrb",
             "gru", "gru_matched", "tied", "tied_matched", "rim"]
ALL_TASKS = ["parity", "modadd", "state", "resetfree", "recall", "compose", "multop", "graph"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--kinds", default=",".join(ALL_KINDS))
    p.add_argument("--tasks", default=",".join(ALL_TASKS))
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--modules", type=int, default=4)
    p.add_argument("--hops", type=int, default=2)
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    kinds = a.kinds.split(",")
    tasks = a.tasks.split(",")
    RES.mkdir(exist_ok=True)
    jobs = [(k, t, s) for k in kinds for t in tasks for s in seeds]
    t0 = time.perf_counter()
    done = 0
    for i, (k, t, s) in enumerate(jobs):
        out = RES / f"run_{k}_{t}_{s}.json"
        if out.exists():
            done += 1
            continue
        cmd = [PY, str(HERE / "train.py"), "--kind", k, "--task", t, "--seed", str(s),
               "--steps", str(a.steps), "--width", str(a.width), "--modules", str(a.modules),
               "--hops", str(a.hops), "--output", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {k} {t} {s}\n{r.stderr[-800:]}", flush=True)
            continue
        done += 1
        el = time.perf_counter() - t0
        print(f"[{i+1}/{len(jobs)}] {k} {t} {s}  ({done} done, {el/60:.1f} min)", flush=True)
    print(f"GRID COMPLETE: {done}/{len(jobs)} runs in {(time.perf_counter()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()