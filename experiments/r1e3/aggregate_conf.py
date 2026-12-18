"""R1.E3 confirmatory aggregation: results/conf_*.json -> results/conf_aggregated.json.

Reports per (kind, task): mean/std accuracy at L32 and L128 across the paired seeds
actually present, plus the paired contrasts the plan names (learned-fixed,
learned-gru_matched, scrb-gru_matched, learned-random). Cells with fewer than the
required number of paired seeds are marked incomplete so a partial run cannot be
mistaken for a finished one.

Usage: python aggregate_conf.py
"""
import json, math, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
LENGTHS = [32, 128]
REQUIRED_SEEDS = 10


def load():
    rows = []
    for f in sorted(RES.glob("conf_*.json")):
        if f.name == "conf_aggregated.json":
            continue
        try:
            rows.append(json.loads(f.read_text())["row"])
        except Exception as e:
            print("skip", f.name, e)
    return rows


def paired(rows, a_kind, b_kind, task, L):
    key = f"L{L}"
    amap = {r["seed"]: r["tests"][key]["accuracy"]
            for r in rows if r["kind"] == a_kind and r["task"] == task}
    bmap = {r["seed"]: r["tests"][key]["accuracy"]
            for r in rows if r["kind"] == b_kind and r["task"] == task}
    seeds = sorted(set(amap) & set(bmap))
    diffs = [amap[s] - bmap[s] for s in seeds]
    if not diffs:
        return None
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    sign_stable = all(d >= 0 for d in diffs) or all(d <= 0 for d in diffs)
    return {"seeds": seeds, "diffs": diffs, "mean": m, "std": sd, "se": se,
            "n": len(diffs), "sign_stable": sign_stable}


def main():
    rows = load()
    print(f"loaded {len(rows)} confirmatory runs")
    if not rows:
        return
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], r["task"])].append(r)

    out = {"n_runs": len(rows), "required_seeds": REQUIRED_SEEDS,
           "cells": {}, "contrasts": {}}

    print("\n=== accuracy (mean) at L32 / L128 ===")
    for (k, t), rs in sorted(by.items()):
        accs = {L: [r["tests"][f"L{L}"]["accuracy"] for r in rs] for L in LENGTHS}
        entry = {
            "kind": k, "task": t, "n_seeds": len(rs),
            "seeds": sorted(r["seed"] for r in rs),
            "complete": len(rs) >= REQUIRED_SEEDS,
            "parameters": statistics.mean(r["parameters"] for r in rs),
            "active_parameters": statistics.mean(r["active_parameters"] for r in rs),
            "train_seconds": statistics.mean(r["train_seconds"] for r in rs),
            "tests": {},
        }
        for L in LENGTHS:
            v = accs[L]
            entry["tests"][f"L{L}"] = {
                "acc_mean": statistics.mean(v),
                "acc_std": statistics.stdev(v) if len(v) > 1 else 0.0,
                "acc_each": v,
                "majority_mean": statistics.mean(r["tests"][f"L{L}"]["majority"] for r in rs),
            }
        out["cells"][f"{k}::{t}"] = entry
        flag = "" if entry["complete"] else "  [INCOMPLETE]"
        print(f"{k:14s} {t:8s} L32={entry['tests']['L32']['acc_mean']:.3f} "
              f"L128={entry['tests']['L128']['acc_mean']:.3f} "
              f"params={entry['parameters']:.0f} act={entry['active_parameters']:.0f} "
              f"t={entry['train_seconds']:.1f}s n={entry['n_seeds']}{flag}")

    print("\n=== paired contrasts (L32) ===")
    contrasts = [("learned", "fixed"), ("learned", "gru_matched"),
                 ("scrb", "gru_matched"), ("learned", "random"),
                 ("learned", "learned_soft")]
    for a, b in contrasts:
        for t in ["parity", "compose", "carry8"]:
            p = paired(rows, a, b, t, 32)
            if p:
                out["contrasts"][f"{a}-{b}::{t}"] = p
                flag = "" if p["n"] >= REQUIRED_SEEDS else "  [INCOMPLETE]"
                stable = "stable" if p["sign_stable"] else "MIXED"
                print(f"{a:14s} - {b:14s} {t:8s} mean={p['mean']:+.3f} se={p['se']:.3f} "
                      f"n={p['n']} {stable}{flag}")

    (RES / "conf_aggregated.json").write_text(json.dumps(out, indent=2))
    incomplete = [k for k, v in out["cells"].items() if not v["complete"]]
    print(f"\nwrote {RES / 'conf_aggregated.json'}")
    if incomplete:
        print(f"INCOMPLETE cells ({len(incomplete)}): {', '.join(sorted(incomplete))}")


if __name__ == "__main__":
    main()