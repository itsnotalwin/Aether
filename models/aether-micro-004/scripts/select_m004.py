"""AETHER-M004 selection scorer (validation evidence only).

Ranks the 6 continuation trajectories x {+5M, +10M, +20M} selection-mode
evaluation records using the frozen lexicographic rule:
  1. in-distribution fixed-length exact rate (higher better)
  2. unseen-formatting fixed-length exact rate (higher better)
  3. free-length terminated-and-exact rate on in-distribution (higher)
  4. validation BPB (lower better)

Only selection-seed evidence (9,000,001+) is read. Final test seeds are
never touched by this script. Writes results/selection.json + prints table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
sys.path.insert(0, str(M004_DIR / "src"))

import common_m004 as C  # noqa: E402

# Actual continued bytes written by the trainer = step * 4096 (config
# milestones are nominal: +1M/+5M/+10M/+20M at steps 244/1220/2441/4882).
# Step 4882 * 4096 = 19_996_672 (verified against cont_A_seed0 summary:
# steps_completed=4882, continued_bytes=19996672).
CANDIDATE_MILESTONES = (4_997_120, 9_998_336, 19_996_672)


def selection_key(rec: dict):
    proc = rec.get("procedural", {})
    def get(split, field, default=0.0):
        return float(proc.get(split, {}).get(field, default))
    ind = get("in_distribution", "fixed_exact_rate")
    fmt = get("unseen_formatting", "fixed_exact_rate")
    free = get("in_distribution", "free_terminated_and_exact_rate")
    val_bpb = float(rec.get("validation_bpb", {}).get("bits_per_byte", float("inf")))
    # Negate for ascending sort convenience where needed.
    return (-ind, -fmt, -free, val_bpb)


def main() -> int:
    sel_dir = C.RESULTS_DIR / "evals" / "selection"
    records = []
    for path in sorted(sel_dir.glob("*.json")):
        if path.name.endswith(".raw.json"):
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        meta = rec.get("checkpoint_metadata", {}) or {}
        cont_bytes = int(meta.get("continued_bytes", 0))
        run = rec.get("run_identity", {}).get("run", path.stem)
        # Only continuation milestones at/above +5M are candidates; parents
        # and +1M are development/reference evidence only.
        is_cont = (cont_bytes in CANDIDATE_MILESTONES) and \
            (rec.get("run_identity", {}).get("experiment") == "aether-micro-004")
        rec["_file"] = path.name
        rec["_continued_bytes"] = cont_bytes
        rec["_run"] = run
        rec["_candidate"] = bool(is_cont)
        records.append(rec)

    candidates = [r for r in records if r["_candidate"]]
    candidates.sort(key=selection_key)

    out = {
        "rule": "lexicographic: in_distribution fixed_exact, unseen_formatting "
                "fixed_exact, in_distribution free terminated+exact, validation BPB",
        "candidates": [],
    }
    for rank, r in enumerate(candidates, 1):
        proc = r.get("procedural", {})
        entry = {
            "rank": rank,
            "run": r["_run"],
            "run_identity": r.get("run_identity", {}),
            "continued_bytes": r["_continued_bytes"],
            "weights": r.get("weights"),
            "weights_sha256": r.get("weights_sha256"),
            "selection_file": r["_file"],
            "in_distribution_fixed_exact": proc.get("in_distribution", {}).get("fixed_exact_rate"),
            "unseen_formatting_fixed_exact": proc.get("unseen_formatting", {}).get("fixed_exact_rate"),
            "in_distribution_free_terminated_and_exact": proc.get("in_distribution", {}).get("free_terminated_and_exact_rate"),
            "in_distribution_free_exact": proc.get("in_distribution", {}).get("free_exact_rate"),
            "in_distribution_free_termination": proc.get("in_distribution", {}).get("free_termination_rate"),
            "validation_bpb": r.get("validation_bpb", {}).get("bits_per_byte"),
            "test_bpb_ignored_for_selection": r.get("test_bpb", {}).get("bits_per_byte"),
        }
        out["candidates"].append(entry)

    if candidates:
        out["selected"] = out["candidates"][0]
    out_path = C.RESULTS_DIR / "selection.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"{'rank':4s} {'run':18s} {'bytes':>9s} {'ind_fix':>8s} {'fmt_fix':>8s} "
          f"{'free_t+e':>9s} {'val_bpb':>8s}")
    for c in out["candidates"]:
        print(f"{c['rank']:4d} {c['run']:18s} {c['continued_bytes']:9d} "
              f"{c['in_distribution_fixed_exact'] or 0:.3f}   "
              f"{c['unseen_formatting_fixed_exact'] or 0:.3f}   "
              f"{c['in_distribution_free_terminated_and_exact'] or 0:.3f}    "
              f"{c['validation_bpb'] or float('nan'):.4f}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
