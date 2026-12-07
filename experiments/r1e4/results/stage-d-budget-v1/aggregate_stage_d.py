"""Aggregate Stage D (stage-d-budget-v1) raw records.

Reads experiments/r1e4/results/stage-d-budget-v1/raw/*.json written by
runner.ResultStore, computes per-condition means/sds over seeds 0-4 at
budget checkpoints 400/800/1600 and lengths 8/16/32/64/128, paired
per-seed differences of learned routing vs the four primary controls
(gru_pm, tied2_pm, fixed, uniform_dense) plus secondary comparisons,
resource summaries, and writes aggregate.json / aggregate.csv / figures.

Run from repo root:  py -3 experiments/r1e4/results/stage-d-budget-v1/aggregate_stage_d.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path("experiments/r1e4/results/stage-d-budget-v1")
RAW = ROOT / "raw"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["gru16", "gru_pm", "tied2_16", "tied2_pm", "fixed",
              "learned_soft_soft", "learned_hard_hard", "uniform_dense"]
SEEDS = [0, 1, 2, 3, 4]
BUDGETS = [400, 800, 1600]
LENGTHS = [8, 16, 32, 64, 128]
PRIMARY_CONTROLS = ["gru_pm", "tied2_pm", "fixed", "uniform_dense"]
THRESHOLD_PP = 5.0


def mean_sd(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.fmean(vals), statistics.stdev(vals)


def load_records():
    records = {}
    for path in sorted(RAW.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        cfg = rec.get("config", {})
        cond = cfg.get("condition")
        seed = cfg.get("seed")
        if cond in CONDITIONS and seed in SEEDS:
            records[(cond, seed)] = rec
    return records


def acc_at(rec, budget, length, hard=False):
    budgets = rec.get("metrics", {}).get("budgets", {})
    entry = budgets.get(str(budget))
    if entry is None:
        if budget == 1600:
            entry = {"eval_by_length": rec["metrics"].get("eval_by_length", {})}
        else:
            return None
    if hard:
        block = entry.get("hard_inference_by_length", {}).get(str(length))
    else:
        block = entry.get("eval_by_length", {}).get(str(length))
    return None if block is None else float(block["accuracy"])


def main():
    records = load_records()
    summary = {"protocol": "stage-d-budget-v1", "n_records": len(records),
               "conditions": {}, "paired_differences_pp": {},
               "resources": {}, "baselines": {}}

    statuses = {}
    for (cond, seed), rec in sorted(records.items()):
        statuses.setdefault(cond, {})[seed] = rec.get("status")
    summary["statuses"] = {c: statuses.get(c, {}) for c in CONDITIONS}

    # per-condition accuracy table
    for cond in CONDITIONS:
        per_budget = {}
        for b in BUDGETS:
            per_len = {}
            for L in LENGTHS:
                vals = [acc_at(records[(cond, s)], b, L)
                        for s in SEEDS if (cond, s) in records]
                m, sd = mean_sd(vals)
                per_len[str(L)] = {"mean": m, "sd": sd, "n": len([v for v in vals if v is not None]),
                                   "per_seed": vals}
            per_budget[str(b)] = per_len
        # hard-inference variant (learned_soft_soft only)
        hard_entry = None
        if cond == "learned_soft_soft":
            hard_entry = {}
            for b in BUDGETS:
                per_len = {}
                for L in LENGTHS:
                    vals = [acc_at(records[(cond, s)], b, L, hard=True)
                            for s in SEEDS if (cond, s) in records]
                    m, sd = mean_sd(vals)
                    per_len[str(L)] = {"mean": m, "sd": sd, "per_seed": vals}
                hard_entry[str(b)] = per_len
        summary["conditions"][cond] = {"budgets": per_budget,
                                       "hard_inference": hard_entry}

    # paired differences (pp): learned_soft_soft (soft & hard inference) and
    # learned_hard_hard vs controls, per budget/length
    def paired(learned_cond, hard, control):
        out = {}
        for b in BUDGETS:
            per_len = {}
            for L in LENGTHS:
                diffs = []
                for s in SEEDS:
                    if (learned_cond, s) in records and (control, s) in records:
                        a = acc_at(records[(learned_cond, s)], b, L, hard=hard)
                        c = acc_at(records[(control, s)], b, L)
                        if a is not None and c is not None:
                            diffs.append(100.0 * (a - c))
                m, sd = mean_sd(diffs)
                per_len[str(L)] = {"mean_pp": m, "sd_pp": sd, "per_seed_pp": diffs,
                                   "meets_5pp": (m is not None and m >= THRESHOLD_PP)}
            out[str(b)] = per_len
        return out

    summary["paired_differences_pp"]["learned_soft_soft_softinf_vs_primary"] = {
        c: paired("learned_soft_soft", False, c) for c in PRIMARY_CONTROLS}
    summary["paired_differences_pp"]["learned_soft_soft_hardinf_vs_primary"] = {
        c: paired("learned_soft_soft", True, c) for c in PRIMARY_CONTROLS}
    summary["paired_differences_pp"]["learned_hard_hard_vs_primary"] = {
        c: paired("learned_hard_hard", False, c) for c in PRIMARY_CONTROLS}
    summary["paired_differences_pp"]["learned_soft_soft_softinf_vs_secondary"] = {
        c: paired("learned_soft_soft", False, c) for c in ["gru16", "tied2_16"]}

    # baselines: identical per (seed,length) across conditions by construction; verify & average
    base_acc = {str(L): [] for L in LENGTHS}
    base_keys = None
    for (cond, s), rec in sorted(records.items()):
        bl = rec.get("metrics", {}).get("baselines", {})
        if base_keys is None and bl:
            base_keys = sorted(bl.keys())
        for L in LENGTHS:
            by_len = bl.get(str(L), {}) if isinstance(bl, dict) else {}
            # structure varies; take best non-majority shortcut if dict of accs, else majority
            vals = []
            if isinstance(by_len, dict):
                for k, v in by_len.items():
                    if isinstance(v, (int, float)):
                        vals.append(v)
            if vals and cond == CONDITIONS[0]:
                base_acc[str(L)].append(max(vals))
    summary["baselines"] = {"keys_example": base_keys,
                            "best_baseline_mean_by_length": {
                                str(L): mean_sd(v)[0] for L, v in base_acc.items()}}

    # resources (mean over seeds)
    for cond in CONDITIONS:
        recs = [records[(cond, s)] for s in SEEDS if (cond, s) in records]
        if not recs:
            continue
        def rget(key):
            return mean_sd([r.get("resources", {}).get(key) for r in recs])[0]
        def mget(key):
            return mean_sd([r.get("metrics", {}).get(key) for r in recs])[0]
        anal_tr = [r.get("resources", {}).get("analytical", {}).get("training") or {} for r in recs]
        anal_inf = [r.get("resources", {}).get("analytical", {}).get("inference") or {} for r in recs]
        lat = [r.get("resources", {}).get("latency") or {} for r in recs]
        summary["resources"][cond] = {
            "parameters": rget("parameters"),
            "train_seconds_mean": mget("train_seconds"),
            "expert_invocations_training_total_mean": mget("expert_invocations_training_total"),
            "expert_invocations_inference_total_mean": mget("expert_invocations_inference_total"),
            "training_dense_forward_macs_mean": mean_sd([a.get("dense_training_forward_macs") for a in anal_tr])[0],
            "training_est_macs_with_backward_mean": mean_sd([a.get("estimated_dense_training_macs_with_backward") for a in anal_tr])[0],
            "inference_known_forward_macs_mean": mean_sd([a.get("known_forward_macs") for a in anal_inf])[0],
            "latency_ms_mean_of_means": mean_sd([x.get("latency_ms_mean") for x in lat])[0],
            "state_dict_bytes": rget("state_dict_bytes"),
        }

    # long-format CSV: one row per condition x seed x budget x length (+ hard variant row flags)
    rows = []
    for cond in CONDITIONS:
        for s in SEEDS:
            rec = records.get((cond, s))
            if rec is None:
                continue
            for b in BUDGETS:
                for L in LENGTHS:
                    a = acc_at(rec, b, L)
                    h = acc_at(rec, b, L, hard=True) if cond == "learned_soft_soft" else None
                    rows.append({"condition": cond, "seed": s, "budget_steps": b,
                                 "length": L, "accuracy": a,
                                 "hard_inference_accuracy_from_same_checkpoint": h,
                                 "status": rec.get("status")})
    with open(ROOT / "aggregate.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                                ["condition", "seed", "budget_steps", "length", "accuracy",
                                 "hard_inference_accuracy_from_same_checkpoint", "status"])
        writer.writeheader()
        writer.writerows(rows)

    (ROOT / "aggregate.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ---- printed tables ----
    print(f"records: {len(records)}/40")
    for c in CONDITIONS:
        print(c, summary["statuses"].get(c))
    print("\n== accuracy mean(sd) @1600 by length ==")
    for cond in CONDITIONS:
        cells = []
        for L in LENGTHS:
            e = summary["conditions"][cond]["budgets"]["1600"][str(L)]
            cells.append(f"L{L} {e['mean']:.3f}({e['sd']:.3f})" if e["mean"] is not None else f"L{L} NA")
        print(f"{cond:20s} " + "  ".join(cells))
    print("\n== learned_soft_soft soft-inf minus controls (pp) @1600 ==")
    for ctrl, tbl in summary["paired_differences_pp"]["learned_soft_soft_softinf_vs_primary"].items():
        cells = []
        for L in LENGTHS:
            e = tbl["1600"][str(L)]
            cells.append(f"L{L} {e['mean_pp']:+.1f}({e['sd_pp']:.1f}){'*' if e['meets_5pp'] else ''}")
        print(f"vs {ctrl:15s} " + "  ".join(cells) + "   (* = mean >= +5pp)")
    print("\n== resources (mean over seeds) ==")
    for cond in CONDITIONS:
        r = summary["resources"].get(cond, {})
        print(f"{cond:20s} params={r.get('parameters')} train_s={r.get('train_seconds_mean'):.1f} "
              f"trainMACfwd={r.get('training_dense_forward_macs_mean'):.3g} "
              f"infMAC={r.get('inference_known_forward_macs_mean'):.3g} "
              f"lat_ms={r.get('latency_ms_mean_of_means'):.2f} "
              f"expTrain={r.get('expert_invocations_training_total_mean'):.3g}")

    make_figures(summary, records)
    print("\nwrote aggregate.json, aggregate.csv, figures/")


def make_figures(summary, records):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"matplotlib unavailable, skipping figures: {e}")
        return

    # 1) accuracy vs budget (one panel per length)
    fig, axes = plt.subplots(1, len(LENGTHS), figsize=(15, 3.4), sharey=True)
    for ax, L in zip(axes, LENGTHS):
        for cond in CONDITIONS:
            means, sds = [], []
            for b in BUDGETS:
                e = summary["conditions"][cond]["budgets"][str(b)][str(L)]
                means.append(e["mean"] if e["mean"] is not None else math.nan)
                sds.append(e["sd"] if e["sd"] is not None else 0.0)
            ax.errorbar(BUDGETS, means, yerr=sds, marker="o", capsize=3, label=cond)
        ax.set_title(f"length {L}")
        ax.set_xlabel("training steps")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("accuracy (mean, sd over seeds 0-4)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Stage D: accuracy vs training budget by evaluation length (registers2)")
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_vs_budget.png", dpi=150)
    plt.close(fig)

    # hard-inference variant overlay for learned_soft_soft
    fig, axes = plt.subplots(1, len(LENGTHS), figsize=(15, 3.4), sharey=True)
    for ax, L in zip(axes, LENGTHS):
        for cond in CONDITIONS:
            means = [summary["conditions"][cond]["budgets"][str(b)][str(L)]["mean"] for b in BUDGETS]
            ax.plot(BUDGETS, means, marker="o", label=cond)
        hard = summary["conditions"]["learned_soft_soft"]["hard_inference"]
        if hard:
            ax.plot(BUDGETS, [hard[str(b)][str(L)]["mean"] for b in BUDGETS],
                    marker="x", linestyle="--", label="learned_soft_soft HARD-INF")
        ax.set_title(f"length {L}")
        ax.set_xlabel("training steps")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("accuracy (mean over seeds)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Stage D: accuracy vs budget (incl. hard top-1 inference on soft-trained checkpoint)")
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_vs_budget_hardinf.png", dpi=150)
    plt.close(fig)

    # 2) accuracy vs length at each budget
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(15, 3.8), sharey=True)
    for ax, b in zip(axes, BUDGETS):
        for cond in CONDITIONS:
            means, sds = [], []
            for L in LENGTHS:
                e = summary["conditions"][cond]["budgets"][str(b)][str(L)]
                means.append(e["mean"] if e["mean"] is not None else math.nan)
                sds.append(e["sd"] if e["sd"] is not None else 0.0)
            ax.errorbar(LENGTHS, means, yerr=sds, marker="o", capsize=3, label=cond)
        ax.set_xscale("log", base=2)
        ax.set_xticks(LENGTHS)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"budget {b} steps")
        ax.set_xlabel("evaluation length")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("accuracy (mean, sd over seeds)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Stage D: accuracy vs evaluation length at each budget (registers2)")
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_vs_length.png", dpi=150)
    plt.close(fig)

    # 3) learning curves (mean loss trace over seeds; stride uniform for 1600-step runs)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for cond in CONDITIONS:
        traces = []
        for s in SEEDS:
            rec = records.get((cond, s))
            if rec is None:
                continue
            tr = rec.get("metrics", {}).get("loss_trace") or []
            if tr:
                traces.append(tr)
        if not traces:
            continue
        n = min(len(t) for t in traces)
        stride = max(1, 1600 // 200)
        xs = [i * stride for i in range(n)]
        mean_tr = [statistics.fmean(t[i] for t in traces) for i in range(n)]
        ax.plot(xs, mean_tr, label=f"{cond} (n={len(traces)})")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (seed-mean of recorded trace)")
    ax.set_title("Stage D: learning curves (registers2, 1600 steps)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=150)
    plt.close(fig)

    # 4) resource comparison (seed-mean analytical MACs, batch32 L8 forward)
    res = summary["resources"]
    x = range(len(CONDITIONS))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar([c for c in CONDITIONS],
                [res.get(c, {}).get("training_dense_forward_macs_mean") or 0 for c in CONDITIONS])
    axes[0].set_title("training-mode dense forward MACs (batch32, L8)")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].bar([c for c in CONDITIONS],
                [res.get(c, {}).get("inference_known_forward_macs_mean") or 0 for c in CONDITIONS])
    axes[1].set_title("inference-mode known forward MACs (batch32, L8)")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    for ax in axes:
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Stage D: analytical MACs by condition (parameter-matched != computation-matched)")
    fig.tight_layout()
    fig.savefig(FIG / "resource_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
