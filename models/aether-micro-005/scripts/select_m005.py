"""Frozen validation-only checkpoint selection (PROTOCOL.md S8).

Candidates: every milestone selection eval (+1M/+2.5M/+5M) of the eight
M005 trajectories. Parents are references (step 0 of M004), never
candidates. Ranking ladder (all higher-better except BPB):

  1. in_distribution fixed_exact_rate
  2. unseen_formatting + combinations fixed_exact_rate (sum)
  3. combined_ood fixed_exact_rate
  4. counterfactual both_fixed_exact_rate
  5. EOA cells only: in_distribution free_terminated_and_exact_rate (else 0)
  6. lower validation BPB
  7. earlier milestone

Writes results/selection.json (winner + full ladder). Final-test evidence
must not exist before this freezes (select refuses --allow-test-present
without the flag, keeping the firewall explicit).

Usage: py -3 scripts/select_m005.py [--allow-test-present]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M005_DIR = HERE.parent
SRC_DIR = M005_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import common_m005 as C  # noqa: E402

EOA_CONDITIONS = ("C", "D")


def ladder_key(entry: dict):
    proc = entry["procedural"]
    ind = proc["in_distribution"]
    run = entry.get("run_identity") or {}
    cond = run.get("condition")
    step5 = ind["free_terminated_and_exact_rate"] if cond in EOA_CONDITIONS else 0.0
    return (
        -ind["fixed_exact_rate"],
        -(proc["unseen_formatting"]["fixed_exact_rate"]
          + proc["combinations"]["fixed_exact_rate"]),
        -proc["combined_ood"]["fixed_exact_rate"],
        -proc["counterfactual"].get("both_fixed_exact_rate", 0.0),
        -step5,
        entry["validation_bpb"]["bits_per_byte"],
        entry["continued_bytes"],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test-present", action="store_true",
                    help="required if test eval files already exist (post-selection reruns)")
    args = ap.parse_args()

    test_dir = C.RESULTS_DIR / "evals" / "test"
    if test_dir.is_dir() and any(test_dir.glob("*.json")) and not args.allow_test_present:
        raise SystemExit("test evals already exist — selection must stay validation-only; "
                         "pass --allow-test-present only for a deliberate post-freeze rerun")

    cfg = C.load_config()
    budget_ok = cfg["budget"]["total_additional_processed_bytes"] == 40_000_000

    sel_dir = C.RESULTS_DIR / "evals" / "selection"
    files = sorted(sel_dir.glob("*.json"))
    files = [f for f in files if not f.name.endswith(".raw.json")]
    entries = []
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        meta = doc.get("checkpoint_metadata") or {}
        continued = meta.get("continued_bytes")
        if continued is None or int(continued) <= 0:
            continue  # parent refs / non-candidates never rank
        entries.append({
            "file": f.name,
            "weights": doc["weights"],
            "weights_sha256": doc["weights_sha256"],
            "run_identity": doc.get("run_identity"),
            "condition": (doc.get("run_identity") or {}).get("condition"),
            "parent_seed": (doc.get("run_identity") or {}).get("parent_seed"),
            "continued_bytes": int(continued),
            "validation_bpb": doc["validation_bpb"],
            "procedural": doc["procedural"],
            "ladder": list(ladder_key({
                "run_identity": doc.get("run_identity"),
                "continued_bytes": int(continued),
                "procedural": doc["procedural"],
                "validation_bpb": doc["validation_bpb"],
            })),
        })
    if not entries:
        raise SystemExit(f"no candidate selection evals in {sel_dir}")

    ranked = sorted(entries, key=ladder_key)
    winner = ranked[0]
    out = {
        "experiment": "aether-micro-005",
        "selection_basis": "validation (selection seed floor 7,000,000) only",
        "ladder": [
            "in_distribution fixed_exact_rate (desc)",
            "unseen_formatting+combinations fixed_exact_rate sum (desc)",
            "combined_ood fixed_exact_rate (desc)",
            "counterfactual both_fixed_exact_rate (desc)",
            "EOA cells (C/D) in_distribution free_terminated_and_exact_rate (desc, else 0)",
            "validation BPB (asc)",
            "continued_bytes (asc)",
        ],
        "budget_aggregate_bytes": cfg["budget"]["total_additional_processed_bytes"],
        "budget_ok_40M": budget_ok,
        "n_candidates": len(ranked),
        "winner": winner,
        "ranking": ranked,
    }
    dest = C.RESULTS_DIR / "selection.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"winner: {winner['weights']} cond={winner['condition']} "
          f"seed={winner['parent_seed']} bytes={winner['continued_bytes']} "
          f"ind_fixed={winner['procedural']['in_distribution']['fixed_exact_rate']:.3f}")
    print(f"wrote {dest} ({len(ranked)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
