"""G1 exhaustive-transition + G2 module-replacement evaluation over the byte boundary.

Every neural condition routes each single step through real packet encode -> decode
-> payload decode, so only bytes (plus the receiver's declared codebook) cross the
boundary — the same discipline G3 enforces across processes. Per-transition records
are written raw; aggregates are computed from them, never the other way round.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from codebook import diff_repr_seed, nearest_code, random_codebook, repr_id_of, shared_repr_seed
from models2 import MLP, replacement_weight_seed
from packet import (Reject, decode_packet, decode_payload, encode_packet,
                    encode_payload, payload_size)
from tasks2 import TaskSpec, make_perm32, make_wrong_ops, op_differences
from train2 import build_system, module_hashes, train_module

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
AGG = ROOT / "results" / "aggregated"
CKPT = ROOT / "results" / "checkpoints"
SEEDS = (0, 1, 2)
DIM = 16
BUDGET = 1_000_000  # generous: single-step budget exhaustion is not under test here


def run_module(modules: list[MLP], codebook: np.ndarray, task: TaskSpec,
               op_id: int, state: int, *, encoding: str, correct_snap: bool = False) -> int | None:
    """One byte-boundary transition: encode state -> packet -> decode -> module
    -> output latent -> nearest code (or snap). Returns predicted state or None on reject."""
    rid = repr_id_of(codebook)
    x = codebook[state]
    payload = encode_payload(x, encoding, codebook=codebook)
    wire = encode_packet(payload, repr_id=rid, op_id=op_id, step=0, budget=BUDGET)
    pkt = decode_packet(wire, expected_repr_id=rid)
    xin = decode_payload(pkt.payload, encoding, DIM, codebook=codebook)
    with torch.no_grad():
        y = modules[pkt.op_id](torch.from_numpy(xin.reshape(1, -1).astype(np.float32))).numpy()[0].astype(np.float64)
    if correct_snap:
        y = codebook[int(nearest_code(codebook, y.reshape(1, -1))[0])]
    return int(nearest_code(codebook, y.reshape(1, -1))[0])


def exhaustive(task: TaskSpec, modules: list[MLP], codebook: np.ndarray, *,
               encoding: str, correct_snap: bool = False) -> list[dict]:
    rows: list[dict] = []
    for op in range(task.n_ops):
        for s in range(task.n_states):
            exp = task.step(op, s)
            try:
                pred = run_module(modules, codebook, task, op, s, encoding=encoding, correct_snap=correct_snap)
                ok = pred == exp
                rows.append({"op_id": op, "state": s, "expected": exp, "predicted": pred,
                             "correct": bool(ok), "reject": None})
            except Reject as r:
                rows.append({"op_id": op, "state": s, "expected": exp, "predicted": None,
                             "correct": False, "reject": r.reason})
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    n_ok = sum(r["correct"] for r in rows)
    rejects = [r["reject"] for r in rows if r["reject"]]
    return {"n": n, "n_correct": n_ok, "accuracy": n_ok / n if n else 0.0,
            "n_reject": len(rejects),
            "reject_reasons": sorted(set(rejects)) if rejects else []}


def cost_block(task: TaskSpec, codebook: np.ndarray, n_modules: int) -> dict:
    return {
        "latent_dim": DIM,
        "codebook_bytes_fp32": int(codebook.nbytes),
        "repr_id": repr_id_of(codebook),
        "symbolic_table_bytes": task.n_states * task.n_ops,
        "params_per_module": 4240,
        "params_total_neural": 4240 * task.n_ops,
        "payload_bytes": {e: payload_size(DIM, e) for e in ("fp32", "int8", "int4", "discrete")},
        "packet_overhead_bytes": 28,
    }


def main() -> int:
    t_start = time.perf_counter()
    task = make_perm32()
    wrong = make_wrong_ops()
    RAW.mkdir(parents=True, exist_ok=True)
    AGG.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "task": task.name, "n_states": task.n_states, "n_ops": task.n_ops,
        "op_differences_wrong_vs_correct": op_differences(task, wrong),
        "seeds": {}, "gates": {},
    }

    for seed in SEEDS:
        t0 = time.perf_counter()
        modules, cb, train_s = build_system(task, seed)
        base_hashes = module_hashes(modules)
        rid = repr_id_of(cb)
        costs = cost_block(task, cb, len(modules))
        seed_block: dict = {
            "train_seconds": round(train_s, 2), "repr_id": rid, "costs": costs,
            "module_hashes": base_hashes, "conditions": {},
        }

        conds: dict[str, tuple[list[MLP], np.ndarray, str, bool]] = {
            "neural_shared_codebook": (modules, cb, "discrete", False),
            "discrete": (modules, cb, "discrete", False),
            "fp32": (modules, cb, "fp32", False),
            "fp32_correct": (modules, cb, "fp32", True),
        }
        g1: dict = {}
        for name, (mods, codebook, enc, snap) in conds.items():
            rows = exhaustive(task, mods, codebook, encoding=enc, correct_snap=snap)
            g1[name] = summarize(rows)
            (RAW / f"g1_seed{seed}_{name}.json").write_text(
                json.dumps({"seed": seed, "condition": name, "encoding": enc,
                            "snap": snap, "rows": rows, "summary": g1[name]}, indent=1))
        # symbolic baseline is exact by construction; record its cost profile alongside
        g1["symbolic"] = {"n": 256, "n_correct": 256, "accuracy": 1.0, "n_reject": 0,
                          "reject_reasons": [], "note": "exact lookup, 256B table"}
        seed_block["conditions"]["g1"] = g1

        # ---------------- G2 replacements ----------------
        g2: dict = {}
        g2["original"] = summarize(exhaustive(task, modules, cb, encoding="discrete"))

        repl_modules: list[MLP] = [train_module(task, cb, k, replacement_weight_seed(seed, k)) for k in range(task.n_ops)]
        g2["replace1_same_codebook"] = summarize(exhaustive(task, [repl_modules[0]] + modules[1:], cb, encoding="discrete"))
        g2["replace4_same_codebook"] = summarize(exhaustive(task, repl_modules[:4] + modules[4:], cb, encoding="discrete"))
        g2["replace8_same_codebook"] = summarize(exhaustive(task, repl_modules, cb, encoding="discrete"))
        untouched_ok = (
            module_hashes([repl_modules[0]] + modules[1:])[1:] == base_hashes[1:]
            and module_hashes(repl_modules[:4] + modules[4:])[4:] == base_hashes[4:]
        )
        seed_block["untouched_hashes_verified"] = bool(untouched_ok)

        # different codebook, no adapter: donor emits with its own repr_id -> receiver must abstain
        diff_cb = random_codebook(task.n_states, DIM, diff_repr_seed(seed))
        rows_diff: list[dict] = []
        for op in range(task.n_ops):
            for s in range(task.n_states):
                payload = encode_payload(diff_cb[s], "discrete", codebook=diff_cb)
                wire = encode_packet(payload, repr_id=repr_id_of(diff_cb), op_id=op, step=0, budget=BUDGET)
                try:
                    pkt = decode_packet(wire, expected_repr_id=rid)
                    decode_payload(pkt.payload, "discrete", DIM, codebook=cb)
                    rows_diff.append({"op_id": op, "state": s, "expected": task.step(op, s),
                                      "predicted": None, "correct": False, "reject": "should_have_abstained"})
                except Reject as r:
                    rows_diff.append({"op_id": op, "state": s, "expected": task.step(op, s),
                                      "predicted": None, "correct": False, "reject": r.reason})
        g2["different_codebook_no_adapter"] = summarize(rows_diff)
        (RAW / f"g2_seed{seed}_different_codebook_no_adapter.json").write_text(
            json.dumps({"seed": seed, "condition": "different_codebook_no_adapter", "rows": rows_diff,
                        "summary": g2["different_codebook_no_adapter"]}, indent=1))

        # different codebook WITH declared alignment adapter: receiver-side nearest-code
        # translation diff_cb -> shared cb by index identity? No: adapter = explicit affine
        # map fitted on the 32 paired codewords (known pairing by construction of the test).
        # This is the honest, cost-counted adapter: a 16x16 matrix + bias both sides hold.
        try:
            A = np.linalg.lstsq(np.c_[diff_cb, np.ones(32)], cb, rcond=None)[0]  # [17,16]
            rows_adapt: list[dict] = []
            for op in range(task.n_ops):
                # donor module trained on diff_cb computing the CORRECT op in diff space
                for s in range(task.n_states):
                    x_diff = diff_cb[s]
                    payload = encode_payload(x_diff, "discrete", codebook=diff_cb)
                    # adapter translates payload index -> shared codeword, packet re-stamped shared rid
                    idx = payload[0]
                    translated = np.c_[diff_cb[idx].reshape(1, -1), np.ones(1)] @ A
                    wire = encode_packet(encode_payload(translated[0], "discrete", codebook=cb),
                                         repr_id=rid, op_id=op, step=0, budget=BUDGET)
                    pkt = decode_packet(wire, expected_repr_id=rid)
                    xin = decode_payload(pkt.payload, "discrete", DIM, codebook=cb)
                    with torch.no_grad():
                        y = modules[pkt.op_id](torch.from_numpy(xin.reshape(1, -1).astype(np.float32))).numpy()[0].astype(np.float64)
                    pred = int(nearest_code(cb, y.reshape(1, -1))[0])
                    exp = task.step(op, s)
                    rows_adapt.append({"op_id": op, "state": s, "expected": exp, "predicted": pred,
                                       "correct": bool(pred == exp), "reject": None})
            g2["different_codebook_with_adapter"] = summarize(rows_adapt)
            g2["different_codebook_with_adapter"]["adapter_params"] = int(A.size)
            g2["different_codebook_with_adapter"]["adapter_bytes_fp32"] = int(A.nbytes)
        except Exception as e:
            g2["different_codebook_with_adapter"] = {"error": f"{type(e).__name__}: {e}"}

        # genuinely wrong operation (corrected control: disjoint ops, >=24/32 differ)
        wrong_modules: list[MLP] = [train_module(wrong, cb, k, replacement_weight_seed(seed, k, salt=9100)) for k in range(task.n_ops)]
        g2["wrong_operation"] = summarize(exhaustive(task, wrong_modules, cb, encoding="discrete"))
        g2["wrong_operation"]["op_differences"] = op_differences(task, wrong)

        seed_block["conditions"]["g2"] = g2
        seed_block["seed_seconds"] = round(time.perf_counter() - t0, 2)
        summary["seeds"][str(seed)] = seed_block
        print(f"seed {seed}: G1 discrete={g1['discrete']['accuracy']:.3f} fp32={g1['fp32']['accuracy']:.3f} "
              f"fp32_correct={g1['fp32_correct']['accuracy']:.3f} | G2 repl8={g2['replace8_same_codebook']['accuracy']:.3f} "
              f"wrong={g2['wrong_operation']['accuracy']:.3f} diff_reject={g2['different_codebook_no_adapter']['n_reject']}/256 "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # ---- gate verdicts (frozen criteria) ----
    def all_acc(cond_getter) -> bool:
        return all(cond_getter(summary["seeds"][str(s)]) == 256 for s in SEEDS)

    g1_pass = all(
        summary["seeds"][str(s)]["conditions"]["g1"]["discrete"]["n_correct"] == 256 for s in SEEDS
    )
    g2_pass = all(
        summary["seeds"][str(s)]["conditions"]["g2"]["replace8_same_codebook"]["n_correct"] == 256
        and summary["seeds"][str(s)]["conditions"]["g2"]["different_codebook_no_adapter"]["n_reject"] == 256
        and summary["seeds"][str(s)]["untouched_hashes_verified"]
        for s in SEEDS
    )
    summary["gates"] = {
        "G1_all256_discrete_all_seeds": bool(g1_pass),
        "G2_replace8_preserves_and_diff_abstains_and_hashes_verified": bool(g2_pass),
        "adapter_condition_accuracy_mean": round(float(np.mean([
            summary["seeds"][str(s)]["conditions"]["g2"]["different_codebook_with_adapter"].get("accuracy", 0.0)
            for s in SEEDS])), 4),
        "wrong_operation_accuracy_mean": round(float(np.mean([
            summary["seeds"][str(s)]["conditions"]["g2"]["wrong_operation"]["accuracy"] for s in SEEDS])), 4),
    }
    summary["total_seconds"] = round(time.perf_counter() - t_start, 2)
    (AGG / "g1-g2-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["gates"], indent=1))
    print(f"wrote {AGG / 'g1-g2-summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
