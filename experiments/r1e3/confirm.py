"""R1.E3 confirmatory runner: N fresh paired seeds, frozen config, per-seed JSON.

Usage:
  python experiments/r1e3/confirm.py --kinds learned,learned_soft,fixed,random,scrb,gru,gru_matched,tied,tied_matched,rim --tasks parity,compose,carry8 --seeds 10,11,12,13,14,15,16,17,18,19 --steps 3000

Writes results/conf_{kind}_{task}_{seed}.json. Does NOT touch exploratory results.
Existing JSON files are skipped, so an interrupted run resumes.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kinds", default="learned,learned_soft,fixed,random,scrb,gru,gru_matched,tied,tied_matched,rim")
    p.add_argument("--tasks", default="parity,compose,carry8")
    p.add_argument("--seeds", default="10,11,12,13,14,15,16,17,18,19")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--modules", type=int, default=4)
    p.add_argument("--hops", type=int, default=2)
    a = p.parse_args()
    kinds = a.kinds.split(",")
    tasks = a.tasks.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    jobs = [(k, t, s) for k in kinds for t in tasks for s in seeds]
    t0 = time.perf_counter()
    for i, (k, t, s) in enumerate(jobs, 1):
        out = outdir / f"conf_{k}_{t}_{s}.json"
        if out.exists():
            print(f"[{i}/{len(jobs)}] skip {k} {t} {s}")
            continue
        cmd = [sys.executable, str(HERE / "train.py"), "--kind", k, "--task", t,
               "--seed", str(s), "--steps", str(a.steps), "--batch", str(a.batch),
               "--width", str(a.width), "--modules", str(a.modules), "--hops", str(a.hops),
               "--output", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {k} {t} {s}\n{r.stderr[-800:]}")
            continue
        el = time.perf_counter() - t0
        print(f"[{i}/{len(jobs)}] {k} {t} {s}  ({el/60:.1f} min)")
    print("done")


if __name__ == "__main__":
    main()