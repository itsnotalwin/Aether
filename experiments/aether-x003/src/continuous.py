"""Phase B — genuine continuous communication (free-running drift) on X002 checkpoints.

X002's G3 re-derived each hop's input codeword from the decoded reply index,
so its "fp32/int8/int4" chains effectively re-snapped every hop
(LIMITATIONS.md admits this). X003 Phase B runs the honest version:

- **free** conditions feed the *actual decoded output vector* into the next
  operation — never a state index reconstructed into a canonical codeword;
- **snap** conditions explicitly snap the decoded vector to the nearest
  codeword before the next hop;
- the symbolic reference trajectory is computed in isolation and used
  **only for scoring** (per-hop correctness, drift vs expected codeword) —
  it never touches runtime state;
- all communication crosses the real worker process boundary, with
  bidirectional byte accounting (both framing prefixes; fix A5/A6).

Checkpoints are the preserved X002 ones (no retraining). Programs are the
paired X002-style programs (seeded, identical across conditions).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chains3 import WorkerClient, WorkerTimeout, decode_reply, hop_bytes  # noqa: E402
from codebook import nearest_code, repr_id_of  # noqa: E402
from packet3 import (  # noqa: E402
    Reject, encode_packet3, encode_payload, payload_size, storage_bytes,
)
from tasks2 import make_perm32  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
AGG = ROOT / "results" / "aggregated"
X002_CKPT = ROOT.parent / "aether-x002" / "results" / "checkpoints"
SEEDS = (0, 1, 2)
DIM = 16
LENGTHS = (8, 32, 128, 1024)
N_PROGRAMS = 10

# (condition name, wire encoding, snap?)
CONDITIONS = [
    ("fp32_free", "fp32", False),
    ("fp32_snap", "fp32", True),
    ("int8_free", "int8", False),
    ("int8_snap", "int8", True),
    ("int4_free", "int4", False),
    ("int4_snap", "int4", True),
    ("discrete", "discrete", False),
]


def make_programs(seed: int) -> dict[int, list[tuple[int, list[int]]]]:
    rng = np.random.default_rng(910000 + seed)  # same program stream as X002 G3
    out = {}
    for L in LENGTHS:
        progs = []
        for _ in range(N_PROGRAMS):
            start = int(rng.integers(0, 32))
            ops = [int(v) for v in rng.integers(0, 8, size=L)]
            progs.append((start, ops))
        out[L] = progs
    return out


def run_program(client, codebook, task, start, ops, encoding, snap):
    """One program. `x` is always a genuine decoded vector — in free mode it
    is whatever the wire carried; snapping only happens when `snap` is set."""
    rid = repr_id_of(codebook)
    L = len(ops)
    x = codebook[start].astype(np.float64).copy()
    expected = start
    symbolic_final = start
    for _op in ops:
        symbolic_final = task.step(_op, symbolic_final)
    hops_correct = 0
    first_error = None
    reject_reason = None
    req_bytes = rep_bytes = 0
    drift_norms, drift_dists, cosines = [], [], []
    t0 = time.perf_counter()
    for step_i, op in enumerate(ops):
        expected = task.step(op, expected)  # scoring-side only
        try:
            payload = encode_payload(x, encoding, codebook=codebook)
            wire = encode_packet3(payload, repr_id=rid, op_id=op, step=step_i, budget=L)
            reply = client.step(wire)
        except WorkerTimeout:
            reject_reason = "worker_timeout"
            req_bytes += 4 + (len(wire) if "wire" in dir() else 0)
            break
        except Reject as r:
            reject_reason = r.reason
            break
        b = hop_bytes(wire, reply)
        req_bytes += b["request_bytes"]
        rep_bytes += b["reply_bytes"]
        try:
            y, reject = decode_reply(codebook, reply, encoding, DIM)
        except Reject as r:
            reject_reason = r.reason
            break
        if reject is not None:
            reject_reason = reject
            break
        exp_vec = codebook[expected]
        drift_norms.append(float(np.linalg.norm(y)) if np.all(np.isfinite(y)) else float("nan"))
        drift_dists.append(float(np.min(np.linalg.norm(codebook - y, axis=1))) if np.all(np.isfinite(y)) else float("nan"))
        denom = (np.linalg.norm(y) * np.linalg.norm(exp_vec)) or 1e-12
        cosines.append(float(y @ exp_vec / denom))
        pred = int(nearest_code(codebook, y.reshape(1, -1))[0])
        if pred == expected:
            hops_correct += 1
        elif first_error is None:
            first_error = step_i
        if snap:
            x = codebook[pred].astype(np.float64).copy()
        else:
            x = y  # free-running: the decoded vector itself drives the next hop
    total_s = time.perf_counter() - t0
    if np.all(np.isfinite(x)):
        final_idx = int(nearest_code(codebook, x.reshape(1, -1))[0])
    else:
        final_idx = -1  # non-finite drift: no valid state; recorded, not guessed
    return {
        "start": start, "expected_final": symbolic_final, "final_from_vector": final_idx,
        "correct_final": bool(final_idx == symbolic_final and reject_reason is None),
        "hops_correct": hops_correct, "first_error": first_error,
        "reject": reject_reason,
        "request_bytes": req_bytes, "reply_bytes": rep_bytes,
        "round_trip_bytes": req_bytes + rep_bytes,
        "drift_norm_mean": float(np.mean(drift_norms)) if drift_norms else None,
        "drift_nearest_dist_mean": float(np.mean(drift_dists)) if drift_dists else None,
        "drift_nearest_dist_final": drift_dists[-1] if drift_dists else None,
        "cosine_expected_mean": float(np.mean(cosines)) if cosines else None,
        "seconds": round(total_s, 4),
    }


def main() -> int:
    t_all = time.perf_counter()
    task = make_perm32()
    RAW.mkdir(parents=True, exist_ok=True)
    AGG.mkdir(parents=True, exist_ok=True)
    summary = {"phase": "B-continuous-drift", "task": task.name,
               "lengths": list(LENGTHS), "n_programs_per_length": N_PROGRAMS,
               "checkpoints": "X002 preserved (perm32_seed{0,1,2}.npz), no retraining",
               "seeds": {}}
    for seed in SEEDS:
        ckpt = X002_CKPT / f"perm32_seed{seed}.npz"
        assert ckpt.exists(), f"missing X002 checkpoint {ckpt}"
        z = np.load(str(ckpt))
        codebook = z["codebook"]
        programs = make_programs(seed)
        seed_block = {
            "repr_id": repr_id_of(codebook),
            "codebook_storage_bytes_actual": storage_bytes(codebook),
            "codebook_dtype": str(codebook.dtype),
            "payload_bytes_per_packet": {e: payload_size(DIM, e) for e in ("fp32", "int8", "int4", "discrete")},
            "packet_overhead_bytes": 28,
            "framing_prefix_bytes_each_direction": 4,
            "conditions": {},
        }
        for name, enc, snap in CONDITIONS:
            client = WorkerClient(ckpt, enc)
            per_len, rows_all = {}, []
            try:
                for L in LENGTHS:
                    rows = []
                    for start, ops in programs[L]:
                        exp_final = start
                        for op in ops:
                            exp_final = task.step(op, exp_final)
                        r = run_program(client, codebook, task, start, ops, enc, snap)
                        assert r["expected_final"] == exp_final
                        rows.append(r)
                        rows_all.append(r)
                    per_len[str(L)] = {
                        "final_accuracy": float(np.mean([r["correct_final"] for r in rows])),
                        "per_hop_accuracy": float(np.mean([r["hops_correct"] / L for r in rows])),
                        "complete_program_success": float(np.mean([r["correct_final"] for r in rows])),
                        "first_error_mean": float(np.mean([r["first_error"] if r["first_error"] is not None else L for r in rows])),
                        "request_bytes_mean": float(np.mean([r["request_bytes"] for r in rows])),
                        "reply_bytes_mean": float(np.mean([r["reply_bytes"] for r in rows])),
                        "round_trip_bytes_mean": float(np.mean([r["round_trip_bytes"] for r in rows])),
                        "reject_program_count": int(sum(1 for r in rows if r["reject"])),
                        "drift_norm_mean": float(np.mean([r["drift_norm_mean"] or 0.0 for r in rows])),
                        "drift_nearest_dist_mean": float(np.mean([r["drift_nearest_dist_mean"] or 0.0 for r in rows])),
                        "drift_nearest_dist_final_mean": float(np.mean([(r["drift_nearest_dist_final"] or 0.0) for r in rows])),
                        "cosine_expected_mean": float(np.mean([r["cosine_expected_mean"] or 0.0 for r in rows])),
                        "seconds_mean": float(np.mean([r["seconds"] for r in rows])),
                    }
            finally:
                client.close()
            seed_block["conditions"][name] = {"encoding": enc, "snap": snap, "per_length": per_len}
            (RAW / f"b_seed{seed}_{name}.json").write_text(json.dumps(
                {"seed": seed, "condition": name, "encoding": enc, "snap": snap,
                 "per_length": per_len, "programs": rows_all}, indent=1))
            print(f"seed {seed} {name}: L1024 final={per_len['1024']['final_accuracy']:.3f} "
                  f"hop={per_len['1024']['per_hop_accuracy']:.4f} "
                  f"drift={per_len['1024']['drift_nearest_dist_final_mean']:.4f}", flush=True)
        summary["seeds"][str(seed)] = seed_block
    summary["total_seconds"] = round(time.perf_counter() - t_all, 2)
    (AGG / "phaseB-summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {AGG / 'phaseB-summary.json'} in {summary['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
