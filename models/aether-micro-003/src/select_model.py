"""Validation-only model selection for AETHER-M003.

Selection uses ONLY evidence not used for final test reporting:
- held-out validation-split BPB (natural language), and
- a dedicated procedural SELECTION split (seeds 6,000,001..3), disjoint from
  the final evaluation seeds (7,000,001..3) and from training seeds.

Rule (frozen): among the 12 main checkpoints, rank by selection
in-distribution autoregressive exact-copy rate; break ties (and require
sanity) with validation BPB. The chosen checkpoint is then evaluated ONCE on
the final held-out test/procedural-evaluation seeds by evaluate.py.

  py -3 src/select_model.py --runs results/runs/main_* --out results/model-selection.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import load_any_checkpoint  # noqa: E402
from procedural import default_config as procedural_config  # noqa: E402
from procedural import generate_eval_items  # noqa: E402
from retrieval_eval import evaluate_items  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
SELECTION_SEEDS = {"eval_in_distribution": 6_000_001,
                   "eval_heldout_template": 6_000_002,
                   "counterfactual": 6_000_003}
SELECTION_ITEMS = 128


def resolve(entry: Path) -> Path:
    if entry.is_dir():
        for n in ("best.weights.pt", "last.weights.pt"):
            if (entry / n).exists():
                return entry / n
    return entry


def evaluate_candidate(path: Path, cfg: dict) -> dict:
    model, meta = load_any_checkpoint(path)
    proc_cfg = cfg.get("procedural_data", {}).get("generator_config") or \
        procedural_config()
    items_id = generate_eval_items(SELECTION_ITEMS, "eval_in_distribution",
                                   SELECTION_SEEDS["eval_in_distribution"],
                                   config=proc_cfg)
    items_ood = generate_eval_items(SELECTION_ITEMS, "eval_heldout_template",
                                    SELECTION_SEEDS["eval_heldout_template"],
                                    config=proc_cfg)
    items_cf = generate_eval_items(64, "counterfactual",
                                   SELECTION_SEEDS["counterfactual"],
                                   config=proc_cfg)
    id_r = evaluate_items(model, items_id, keep_samples=0)
    ood_r = evaluate_items(model, items_ood, keep_samples=0)
    cf_r = evaluate_items(model, items_cf, keep_samples=0)
    run_json = path.parent / "run.json"
    summary_json = path.parent / "summary.json"
    val_bpb = None
    if run_json.exists():
        run_data = json.loads(run_json.read_text(encoding="utf-8"))
        val_bpb = run_data.get("best_val_bits_per_byte")
        if val_bpb is None:
            val_bpb = (run_data.get("final_metrics") or {}).get(
                "best_val_bits_per_byte")
    if val_bpb is None and summary_json.exists():
        summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
        val_bpb = summary_data.get("best_val_bits_per_byte")
        if val_bpb is None:
            val_bpb = (summary_data.get("final_metrics") or {}).get(
                "best_val_bits_per_byte")
    return {
        "checkpoint": str(path),
        "run_dir": str(path.parent),
        "arch": meta["arch"],
        "condition": meta.get("condition"),
        "seed": meta.get("seed"),
        "parameters": meta["parameters"],
        "validation_bits_per_byte": val_bpb,
        "selection_in_distribution": id_r["autoregressive"],
        "selection_heldout_template": ood_r["autoregressive"],
        "selection_counterfactual": cf_r.get("counterfactual"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cands = []
    for entry in args.runs:
        p = resolve(Path(entry))
        if not p.exists():
            print(f"missing checkpoint: {p}", file=sys.stderr)
            continue
        rec = evaluate_candidate(p, cfg)
        cands.append(rec)
        print(f"{rec['arch']:12s} {rec['condition']:8s} seed={rec['seed']} "
              f"val_bpb={rec['validation_bits_per_byte']} "
              f"sel_exact={rec['selection_in_distribution']['exact_item_rate']:.3f} "
              f"sel_byte={rec['selection_in_distribution']['per_byte_accuracy']:.3f}")
    if not cands:
        raise SystemExit("no candidates")
    ranked = sorted(
        cands,
        key=lambda r: (
            -(r["selection_in_distribution"]["exact_item_rate"] or 0.0),
            -(r["selection_in_distribution"]["per_byte_accuracy"] or 0.0),
            r["validation_bits_per_byte"] if r["validation_bits_per_byte"] is not None else 1e9,
        ),
    )
    chosen = ranked[0]
    result = {
        "experiment": "aether-micro-003",
        "rule": ("Rank by selection in-distribution autoregressive exact-copy rate, "
                 "then per-byte accuracy, then validation BPB. Selection seeds "
                 "6,000,001-3 are disjoint from final evaluation seeds 7,000,001-3 "
                 "and from training seeds. Final test metrics are not used."),
        "selection_seeds": SELECTION_SEEDS,
        "selection_items": SELECTION_ITEMS,
        "candidates": cands,
        "ranking": [
            {"rank": i + 1, "run_dir": r["run_dir"], "arch": r["arch"],
             "condition": r["condition"], "seed": r["seed"],
             "selection_exact": r["selection_in_distribution"]["exact_item_rate"],
             "selection_byte": r["selection_in_distribution"]["per_byte_accuracy"],
             "validation_bits_per_byte": r["validation_bits_per_byte"]}
            for i, r in enumerate(ranked)],
        "selected": chosen,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"selected: {chosen['run_dir']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
