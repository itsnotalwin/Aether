"""Phase E — single-step generalization gate (frozen EXPERIMENT-PLAN.md).

Trains independent per-op modules (D1, D2, D3-frozen) + D4 joint baseline
on TRAIN inputs only; evaluates seen / validation / test complete-state and
per-register exact match. Gate (per-seed MINIMUM over seeds 0,1,2 — the
harsher pre-registered rule): seen >= 95% AND held-out (validation) >= 90%.

The test split is evaluated once here for reporting only; no configuration
is selected on it (all hyperparameters were frozen before training).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import codecs3  # noqa: E402
import regops  # noqa: E402
import splits3  # noqa: E402

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]
GATE_SEEN = 0.95
GATE_HELDOUT = 0.90


def evaluate_predictor(predict, split) -> dict:
    out = {}
    for part in ("train", "validation", "test"):
        states = split[part]
        per_op = {}
        reg_a = reg_b = both = 0
        total = 0
        for op in range(regops.N_OPS):
            ok = za = zb = 0
            for s in states:
                pred_a, pred_b = predict(op, s)
                ea, eb = regops.step_pair(op, *regops.split_state(s))
                za += int(pred_a == ea)
                zb += int(pred_b == eb)
                ok += int(pred_a == ea and pred_b == eb)
            per_op[regops.OP_NAMES[op]] = {
                "complete": round(ok / len(states), 4),
                "a_exact": round(za / len(states), 4),
                "b_exact": round(zb / len(states), 4),
            }
            reg_a += za; reg_b += zb; both += ok; total += len(states)
        out[part] = {
            "complete": round(both / total, 4),
            "a_exact": round(reg_a / total, 4),
            "b_exact": round(reg_b / total, 4),
            "per_op": per_op,
        }
    return out


def eval_modules(codec, modules, split) -> dict:
    def predict(op, s):
        x = torch.from_numpy(codec.encode(s)).float().unsqueeze(0)
        with torch.no_grad():
            y = modules[op](x).numpy()[0].astype(np.float64)
        return codec.decode_pair(y)
    return evaluate_predictor(predict, split)


def eval_joint(codec, net, split) -> dict:
    def predict(op, s):
        a, b = regops.split_state(s)
        onehot = np.zeros(regops.N_OPS)
        onehot[op] = 1.0
        x = torch.from_numpy(np.concatenate([codec.encode_pair(a, b), onehot])).float().unsqueeze(0)
        with torch.no_grad():
            y = net(x).numpy()[0].astype(np.float64)
        return codec.decode_pair(y)
    return evaluate_predictor(predict, split)


def eval_symbolic(split) -> dict:
    def predict(op, s):
        return regops.step_pair(op, *regops.split_state(s))
    return evaluate_predictor(predict, split)


def params_and_bytes(kind: str, modules=None, net=None, codec=None) -> dict:
    if kind == "D5_symbolic":
        return {"params": 0, "storage_bytes": regops.symbolic_storage_bytes()["constants_bytes"],
                "repr_storage_bytes": 0, "per_op_flops": 0}
    if kind == "D4_joint":
        return {"params": net.n_params(), "storage_bytes": codecs3.param_bytes(net),
                "repr_storage_bytes": codec.storage_bytes(), "per_op_flops": net.flops()}
    per = modules[0].n_params()
    return {"params_total": per * regops.N_OPS, "params_per_module": per,
            "storage_bytes": sum(codecs3.param_bytes(m) for m in modules),
            "repr_storage_bytes": codec.storage_bytes(), "per_op_flops": modules[0].flops()}


def run_seed(seed: int, split) -> dict:
    t0 = time.time()
    result = {"seed": seed, "steps": codecs3.STEPS, "lr": codecs3.LR, "archs": {}}

    d2 = codecs3.FactoredCodebook(seed)
    mods_d2 = [codecs3.train_op_module(d2, op, split["train"], seed)
               for op in range(regops.N_OPS)]
    result["archs"]["D2_factored"] = {
        **params_and_bytes("D2_factored", modules=mods_d2, codec=d2),
        "eval": eval_modules(d2, mods_d2, split)}

    d1 = codecs3.FullStateCodebook(seed)
    mods_d1 = [codecs3.train_op_module(d1, op, split["train"], seed)
               for op in range(regops.N_OPS)]
    result["archs"]["D1_full_state"] = {
        **params_and_bytes("D1_full_state", modules=mods_d1, codec=d1),
        "eval": eval_modules(d1, mods_d1, split)}

    d4 = codecs3.train_joint(d2, split, seed)
    result["archs"]["D4_joint"] = {
        **params_and_bytes("D4_joint", net=d4, codec=d2),
        "eval": eval_joint(d2, d4, split)}

    d3 = codecs3.LearnedFactored(seed)
    d3_loss = d3.fit_local()
    mods_d3 = [codecs3.train_op_module(d3, op, split["train"], seed)
               for op in range(regops.N_OPS)]
    result["archs"]["D3_learned_factored_joint"] = {
        **params_and_bytes("D3_learned_factored_joint", modules=mods_d3, codec=d3),
        "probe_loss": d3_loss,
        "eval": eval_modules(d3, mods_d3, split)}

    result["runtime_s"] = round(time.time() - t0, 1)
    return result


def gate_row(per_seed: list[dict], arch: str) -> dict:
    seen = [r["archs"][arch]["eval"]["train"]["complete"] for r in per_seed]
    held = [r["archs"][arch]["eval"]["validation"]["complete"] for r in per_seed]
    return {"seen_min": min(seen), "seen_mean": round(float(np.mean(seen)), 4),
            "heldout_min": min(held), "heldout_mean": round(float(np.mean(held)), 4),
            "passes": bool(min(seen) >= GATE_SEEN and min(held) >= GATE_HELDOUT),
            "seen_per_seed": seen, "heldout_per_seed": held}


def main() -> int:
    split = splits3.build_split()
    per_seed = []
    for seed in SEEDS:
        t0 = time.time()
        r = run_seed(seed, split)
        per_seed.append(r)
        path = ROOT / "results" / "raw" / f"phaseE_seed{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(f"[seed {seed}] done in {time.time()-t0:.0f}s")
        for arch, v in r["archs"].items():
            e = v["eval"]
            print(f"  {arch:<28} seen={e['train']['complete']:.4f} "
                  f"val={e['validation']['complete']:.4f} test={e['test']['complete']:.4f}")

    gates = {arch: gate_row(per_seed, arch)
             for arch in ("D1_full_state", "D2_factored", "D3_learned_factored_joint", "D4_joint")}
    sym = eval_symbolic(split)
    summary = {
        "gate": {"seen_threshold": GATE_SEEN, "heldout_threshold": GATE_HELDOUT,
                 "rule": "per-seed minimum over seeds 0,1,2 (validation), frozen pre-training"},
        "per_seed_paths": [f"results/raw/phaseE_seed{s}.json" for s in SEEDS],
        "archs": gates,
        "D5_symbolic": {"eval": sym,
                        "storage_bytes": regops.symbolic_storage_bytes()["constants_bytes"]},
        "any_pass": any(g["passes"] for g in gates.values()),
    }
    path = ROOT / "results" / "aggregated" / "phaseE-summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\nPhase E gate (per-seed minimum):")
    for arch, g in gates.items():
        print(f"  {arch:<28} seen_min={g['seen_min']:.4f} heldout_min={g['heldout_min']:.4f} "
              f"-> {'PASS' if g['passes'] else 'fail'}")
    print(f"Any architecture passes: {summary['any_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
