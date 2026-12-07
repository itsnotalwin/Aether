"""R1.E3 aggregation: read results/run_*.json -> results/aggregated.json + printed tables.

Reports per (kind, task): mean/std accuracy at each eval length across seeds, plus
chance and majority baselines. Also param/active-param/time means.
"""
import json, math, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
LENGTHS = [8, 16, 32, 64, 128]


def load():
    rows = []
    for f in sorted(RES.glob("run_*.json")):
        try:
            rows.append(json.loads(f.read_text())["row"])
        except Exception as e:
            print("skip", f.name, e)
    return rows


def agg(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], r["task"])].append(r)
    out = {}
    for (k, t), rs in sorted(by.items()):
        seeds = sorted(r["seed"] for r in rs)
        entry = {"kind": k, "task": t, "seeds": seeds, "n_seeds": len(rs),
                 "parameters": statistics.mean(r["parameters"] for r in rs),
                 "active_parameters": statistics.mean(r["active_parameters"] for r in rs),
                 "train_seconds": statistics.mean(r["train_seconds"] for r in rs),
                 "tests": {}}
        for L in LENGTHS:
            key = f"L{L}"
            accs = [r["tests"][key]["accuracy"] for r in rs]
            majs = [r["tests"][key]["majority"] for r in rs]
            ents = [r["tests"][key]["route_entropy"] for r in rs if r["tests"][key]["route_entropy"]]
            entry["tests"][key] = {
                "acc_mean": statistics.mean(accs),
                "acc_std": statistics.stdev(accs) if len(accs) > 1 else 0.0,
                "acc_each": accs,
                "majority_mean": statistics.mean(majs),
                "route_entropy_mean": statistics.mean(ents) if ents else None,
            }
            # dropout variant if present
            dkey = f"L{L}_d25"
            if rs and dkey in rs[0]["tests"]:
                daccs = [r["tests"][dkey]["accuracy"] for r in rs]
                entry["tests"][key]["d25_acc_mean"] = statistics.mean(daccs)
                entry["tests"][key]["d25_acc_std"] = statistics.stdev(daccs) if len(daccs) > 1 else 0.0
        out[f"{k}::{t}"] = entry
    return out


def paired(rows, a_kind, b_kind, task, L):
    """Paired difference a-b per seed at length L."""
    key = f"L{L}"
    amap = {r["seed"]: r["tests"][key]["accuracy"] for r in rows if r["kind"] == a_kind and r["task"] == task}
    bmap = {r["seed"]: r["tests"][key]["accuracy"] for r in rows if r["kind"] == b_kind and r["task"] == task}
    seeds = sorted(set(amap) & set(bmap))
    diffs = [amap[s] - bmap[s] for s in seeds]
    if not diffs:
        return None
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    return {"seeds": seeds, "diffs": diffs, "mean": m, "std": sd, "se": se,
            "n": len(diffs)}


def main():
    rows = load()
    print(f"loaded {len(rows)} runs")
    a = agg(rows)
    (RES / "aggregated.json").write_text(json.dumps(a, indent=2))
    # print a compact table: accuracy at L32 and L128 per kind/task
    print("\n=== accuracy (mean) at L32 / L128 ===")
    for key, e in a.items():
        t32 = e["tests"]["L32"]["acc_mean"]
        t128 = e["tests"]["L128"]["acc_mean"]
        maj = e["tests"]["L32"]["majority_mean"]
        print(f"{key:28s} L32={t32:.3f} L128={t128:.3f} maj={maj:.3f} "
              f"params={e['parameters']:.0f} act={e['active_parameters']:.0f} "
              f"t={e['train_seconds']:.1f}s seeds={e['n_seeds']}")
    # key paired contrasts
    print("\n=== paired: learned - fixed (L32) ===")
    for t in ["parity", "modadd", "state", "resetfree", "recall", "compose", "multop", "graph"]:
        p = paired(rows, "learned", "fixed", t, 32)
        if p:
            print(f"{t:10s} mean={p['mean']:+.3f} se={p['se']:.3f} n={p['n']} diffs={[round(x,3) for x in p['diffs']]}")
    print("\n=== paired: learned - gru (L32) ===")
    for t in ["parity", "modadd", "state", "resetfree", "recall", "compose", "multop", "graph"]:
        p = paired(rows, "learned", "gru", t, 32)
        if p:
            print(f"{t:10s} mean={p['mean']:+.3f} se={p['se']:.3f} n={p['n']}")


if __name__ == "__main__":
    main()