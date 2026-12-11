"""Aggregate M003 evaluation results into mean/sd tables and criteria checks.

Reads results/evaluation.json (final held-out test) and writes
results/aggregates.json plus a portable markdown table file.

  py -3 src/aggregate.py --evaluation results/evaluation.json --out results/aggregates.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def mean_sd(values):
    vals = [v for v in values if v is not None and
            not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": statistics.mean(vals),
            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals)}


def _distance_ge64_exact(ret: dict):
    """Item-weighted exact-copy rate pooled over distance buckets >= 64 bytes.

    Buckets in the evaluation output are "64-95" and "96-127"; pooling by
    exact_items/n_items (not averaging bucket rates) matches the frozen
    "retrieval at distance >= 64" criterion.
    """
    by_distance = (ret or {}).get("eval_in_distribution", {}).get("by_distance", {})
    exact = 0
    n = 0
    for bucket, rec in by_distance.items():
        try:
            lo = int(str(bucket).split("-", 1)[0])
        except (ValueError, IndexError):
            continue
        if lo < 64:
            continue
        exact += int(rec.get("exact_items") or 0)
        n += int(rec.get("n_items") or 0)
    if n == 0:
        return None
    return exact / n


def group_runs(runs):
    groups: dict[str, list[dict]] = {}
    for r in runs:
        key = f"{r['arch']}+{r['condition']}"
        groups.setdefault(key, []).append(r)
    return groups


def summarize(run: dict) -> dict:
    lang = run["language"]
    ctx = run["context"]["sweep_test"]["limits"]
    ret = run["retrieval"]
    rep = run["context"]["repeat_probe_test"]
    cf = run["context"]["earlier_context_counterfactual_test"]
    greedy_rep = [g["greedy_stats"]["repeated_trigram_rate"]
                  for g in run["generations"]]
    sampled_rep = [g["sampled_stats"]["repeated_trigram_rate"]
                   for g in run["generations"]]
    valid_utf8 = [g["sampled_stats"]["valid_utf8"] for g in run["generations"]]
    return {
        "validation_bits_per_byte": lang["validation"]["bits_per_byte"],
        "test_bits_per_byte": lang["test"]["bits_per_byte"],
        "test_next_byte_accuracy": lang["test"]["next_byte_accuracy"],
        "context_gain_bits_9_to_128": (
            ctx["9"]["bits_per_byte"] - ctx["128"]["bits_per_byte"]),
        "repeat_probe_gain_bits": rep.get("gain_bits"),
        "natural_counterfactual_mean_tv": cf.get("mean_total_variation"),
        "retrieval_in_distribution_exact": ret["eval_in_distribution"]["autoregressive"]["exact_item_rate"],
        "retrieval_in_distribution_byte": ret["eval_in_distribution"]["autoregressive"]["per_byte_accuracy"],
        "retrieval_heldout_exact": ret["eval_heldout_template"]["autoregressive"]["exact_item_rate"],
        "retrieval_heldout_byte": ret["eval_heldout_template"]["autoregressive"]["per_byte_accuracy"],
        "counterfactual_change_rate": ret["counterfactual"].get("counterfactual", {}).get("answer_change_rate"),
        "counterfactual_both_exact": ret["counterfactual"].get("counterfactual", {}).get("both_exact_rate"),
        "teacher_forced_bits_per_byte": ret["eval_in_distribution"]["teacher_forced_diagnostic"]["bits_per_byte"],
        "retrieval_distance_ge64_exact": _distance_ge64_exact(ret),
        "greedy_repeated_trigram_rate": statistics.mean(greedy_rep) if greedy_rep else None,
        "sampled_repeated_trigram_rate": statistics.mean(sampled_rep) if sampled_rep else None,
        "sampled_utf8_valid_rate": (sum(1 for v in valid_utf8 if v) / len(valid_utf8)) if valid_utf8 else None,
        "inference_bytes_per_second": run["resources"]["inference_bytes_per_second"],
        "parameters": run["parameters"],
        "weight_bytes": run["weight_bytes"],
        "approx_macs_per_position": run["approx_macs_per_position"],
        "train_bytes": run["train_bytes"],
    }


def criteria_for(group: dict, baseline_natural: dict | None,
                 conv_mixed: dict | None = None) -> dict:
    m = group["mean"]
    out = {}
    exact = m["retrieval_in_distribution_exact"]
    out["min_50pct_in_distribution_exact_copy"] = {
        "value": exact, "threshold": 0.50,
        "pass": (exact is not None and exact >= 0.50)}
    out["heldout_template_20pct"] = {
        "value": m["retrieval_heldout_exact"], "threshold": 0.20,
        "pass": (m["retrieval_heldout_exact"] is not None and
                 m["retrieval_heldout_exact"] >= 0.20)}
    out["counterfactual_change_90pct"] = {
        "value": m["counterfactual_change_rate"], "threshold": 0.90,
        "pass": (m["counterfactual_change_rate"] is not None and
                 m["counterfactual_change_rate"] >= 0.90)}
    out["counterfactual_both_exact_50pct"] = {
        "value": m["counterfactual_both_exact"], "threshold": 0.50,
        "pass": (m["counterfactual_both_exact"] is not None and
                 m["counterfactual_both_exact"] >= 0.50)}
    out["distance_ge64_exact_30pct"] = {
        "value": m["retrieval_distance_ge64_exact"], "threshold": 0.30,
        "pass": (m["retrieval_distance_ge64_exact"] is not None and
                 m["retrieval_distance_ge64_exact"] >= 0.30)}
    if conv_mixed is not None:
        cm = conv_mixed["mean"]
        if exact is not None and cm["retrieval_in_distribution_exact"] is not None:
            out["hybrid_plus10pp_vs_conv_mixed"] = {
                "value": exact - cm["retrieval_in_distribution_exact"],
                "threshold": 0.10,
                "pass": (exact - cm["retrieval_in_distribution_exact"] >= 0.10)}
        hv = m["retrieval_heldout_exact"]
        cv = cm["retrieval_heldout_exact"]
        if hv is not None and cv is not None:
            out["heldout_plus5pp_vs_conv_mixed"] = {
                "value": hv - cv, "threshold": 0.05, "pass": (hv - cv >= 0.05)}
    if baseline_natural is not None and baseline_natural["mean"]["test_bits_per_byte"]:
        base = baseline_natural["mean"]["test_bits_per_byte"]
        val = m["test_bits_per_byte"]
        rel = (val - base) / base if val is not None else None
        out["natural_bpb_within_5pct_of_natural_control"] = {
            "value": rel, "threshold": 0.05,
            "pass": (rel is not None and rel <= 0.05)}
    return out


def fmt(x, digits=3):
    if x is None:
        return "-"
    return f"{x:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation", default=str(HERE / "results" / "evaluation.json"))
    ap.add_argument("--out", default=str(HERE / "results" / "aggregates.json"))
    ap.add_argument("--tables", default=str(HERE / "report" / "TABLES.md"))
    args = ap.parse_args(argv)
    report = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    runs = report["runs"]
    groups = group_runs(runs)
    agg = {}
    for key, rs in sorted(groups.items()):
        per_run = [summarize(r) for r in rs]
        metric_names = per_run[0].keys()
        agg[key] = {
            "n": len(rs),
            "arch": rs[0]["arch"],
            "condition": rs[0]["condition"],
            "seeds": [r["seed"] for r in rs],
            "mean": {k: mean_sd([r[k] for r in per_run])["mean"] for k in metric_names},
            "sd": {k: mean_sd([r[k] for r in per_run])["sd"] for k in metric_names},
        }
    baseline_natural = agg.get("hybrid+natural")
    conv_mixed_agg = agg.get("conv+mixed")
    for key, g in agg.items():
        g["criteria"] = criteria_for(g, baseline_natural, conv_mixed_agg)
    out = {"experiment": report.get("experiment"),
           "evaluation_schema": report.get("schema"),
           "config_file_sha256": report.get("config_file_sha256"),
           "baselines": report.get("baselines"),
           "groups": agg}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = ["# AETHER-M003 - aggregate tables", "",
             "Mean +/- sample sd over paired seeds. Auto-generated by src/aggregate.py.", ""]
    lines += ["## Language quality (fresh test)", "",
              "| model+condition | params | val BPB | test BPB | test acc | ctx gain (9->128) | repeat gain |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    order = ["hybrid+natural", "hybrid+mixed", "conv+natural", "conv+mixed",
             "transformer+natural", "transformer+mixed"]
    for key in order:
        if key not in agg:
            continue
        g = agg[key]
        lines.append(
            f"| {key} | {int(g['mean']['parameters'])} | "
            f"{fmt(g['mean']['validation_bits_per_byte'])} +/- {fmt(g['sd']['validation_bits_per_byte'])} | "
            f"{fmt(g['mean']['test_bits_per_byte'])} +/- {fmt(g['sd']['test_bits_per_byte'])} | "
            f"{fmt(g['mean']['test_next_byte_accuracy'])} | "
            f"{fmt(g['mean']['context_gain_bits_9_to_128'], 4)} | "
            f"{fmt(g['mean']['repeat_probe_gain_bits'], 4)} |")
    lines += ["", "## Retrieval (genuine autoregressive generation)", "",
              "| model+condition | in-dist exact | in-dist byte | held-out exact | held-out byte | CF change | CF both-exact | teacher-forced BPB (diagnostic) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in order:
        if key not in agg:
            continue
        g = agg[key]
        lines.append(
            f"| {key} | {fmt(g['mean']['retrieval_in_distribution_exact'])} | "
            f"{fmt(g['mean']['retrieval_in_distribution_byte'])} | "
            f"{fmt(g['mean']['retrieval_heldout_exact'])} | "
            f"{fmt(g['mean']['retrieval_heldout_byte'])} | "
            f"{fmt(g['mean']['counterfactual_change_rate'])} | "
            f"{fmt(g['mean']['counterfactual_both_exact'])} | "
            f"{fmt(g['mean']['teacher_forced_bits_per_byte'], 3)} |")
    lines += ["", "## Generation / resources", "",
              "| model+condition | greedy rep3 | sampled rep3 | sampled UTF-8 valid | inference B/s | MACs/byte |",
              "|---|---:|---:|---:|---:|---:|"]
    for key in order:
        if key not in agg:
            continue
        g = agg[key]
        lines.append(
            f"| {key} | {fmt(g['mean']['greedy_repeated_trigram_rate'])} | "
            f"{fmt(g['mean']['sampled_repeated_trigram_rate'])} | "
            f"{fmt(g['mean']['sampled_utf8_valid_rate'])} | "
            f"{fmt(g['mean']['inference_bytes_per_second'], 1)} | "
            f"{int(g['mean']['approx_macs_per_position'])} |")
    lines += ["", "## Baselines (fresh test)", ""]
    base = report.get("baselines", {}).get("test", {})
    if base:
        lines += ["| baseline | bits/byte | next-byte acc |", "|---|---:|---:|"]
        for name, rec in base.items():
            lines.append(f"| {name} | {fmt(rec['bits_per_byte'])} | "
                         f"{fmt(rec['next_byte_accuracy'])} |")
    lines += ["", "## Frozen criteria checks", "",
              "| criterion | hybrid+mixed value | pass |", "|---|---:|---|"]
    for name, rec in agg.get("hybrid+mixed", {}).get("criteria", {}).items():
        lines.append(f"| {name} | {fmt(rec['value'])} | {rec['pass']} |")
    Path(args.tables).parent.mkdir(parents=True, exist_ok=True)
    Path(args.tables).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.tables}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
