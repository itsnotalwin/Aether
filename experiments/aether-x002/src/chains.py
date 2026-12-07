"""G3 long-chain evaluation driver. Bytes-only boundary via worker subprocess."""
from __future__ import annotations
import json, struct, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from codebook import nearest_code, repr_id_of
from packet import STATUS_FAIL, decode_packet, decode_payload, encode_packet, encode_payload, payload_size
from tasks2 import make_perm32
from train2 import build_system, module_hashes, save_system
ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
RAW = ROOT / "results" / "raw"
AGG = ROOT / "results" / "aggregated"
CKPT_DIR = ROOT / "results" / "checkpoints"
SEEDS = (0, 1, 2)
DIM = 16
LENGTHS = (8, 32, 128, 256, 512, 1024)
N_PROGRAMS = 10
# probe-append-marker-1


class WorkerClient:
    def __init__(self, ckpt, encoding):
        self.encoding = encoding
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(SRC / "worker.py"), str(ckpt),
             f"--encoding={encoding}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)

    def _read_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("worker closed pipe")
            buf.extend(chunk)
        return bytes(buf)

    def step(self, wire):
        self.proc.stdin.write(struct.pack("<I", len(wire)) + wire)
        self.proc.stdin.flush()
        (n,) = struct.unpack("<I", self._read_exact(4))
        return self._read_exact(n)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        return self.proc.wait(timeout=60)


def make_programs(task, seed):
    rng = np.random.default_rng(910000 + seed)
    out = {}
    for L in LENGTHS:
        progs = []
        for _ in range(N_PROGRAMS):
            start = int(rng.integers(0, task.n_states))
            ops = [int(v) for v in rng.integers(0, task.n_ops, size=L)]
            progs.append((start, ops))
        out[L] = progs
    return out


def symbolic_final(task, start, ops):
    s = start
    for op in ops:
        s = task.step(op, s)
    return s


def run_chain_worker(client, codebook, task, start, ops, encoding, snap=False):
    """One program through the worker. Driver holds no latents: it sends codewords."""
    rid = repr_id_of(codebook)
    L = len(ops)
    state_idx = start
    expected = start
    transmitted = 0
    t_ser = t_des = 0.0
    first_error = None
    reject_reason = None
    hops_correct = 0
    t0 = time.perf_counter()
    for step_i, op in enumerate(ops):
        expected = task.step(op, expected)
        x = codebook[state_idx]
        ts = time.perf_counter()
        payload = encode_payload(x, encoding, codebook=codebook)
        wire = encode_packet(payload, repr_id=rid, op_id=op, step=step_i, budget=L)
        t_ser += time.perf_counter() - ts
        transmitted += len(wire)
        reply = client.step(wire)
        td = time.perf_counter()
        pkt = decode_packet(reply, expected_repr_id=rid)
        if pkt.status == STATUS_FAIL:
            idx = pkt.payload[0] if pkt.payload else -1
            reject_reason = REASONS[idx] if 0 <= idx < len(REASONS) else "worker_reject"
            break
        y = decode_payload(pkt.payload, encoding, DIM, codebook=codebook)
        if snap:
            y = codebook[int(nearest_code(codebook, y.reshape(1, -1))[0])]
        t_des += time.perf_counter() - td
        pred = int(nearest_code(codebook, y.reshape(1, -1))[0])
        if pred == expected:
            hops_correct += 1
        elif first_error is None:
            first_error = step_i
        state_idx = pred
    total_s = time.perf_counter() - t0
    return {"final": state_idx, "transmitted_bytes": transmitted,
            "ser_s": round(t_ser, 6), "des_s": round(t_des, 6),
            "total_s": round(total_s, 6), "reject": reject_reason,
            "first_error": first_error, "hops_correct": hops_correct}


def eval_condition(task, codebook, ckpt, programs, encoding, snap=False):
    """All lengths x programs for one neural condition via one worker process."""
    client = WorkerClient(ckpt, encoding)
    rows = []
    try:
        per_len = {}
        for L in LENGTHS:
            accs, hops, fes, byt, sers, dess, tots, rejs, absts = [], [], [], [], [], [], [], [], []
            for start, ops in programs[L]:
                exp_final = symbolic_final(task, start, ops)
                r = run_chain_worker(client, codebook, task, start, ops, encoding, snap)
                r["expected_final"] = exp_final
                r["correct_final"] = bool(r["final"] == exp_final and r["reject"] is None)
                r["start"] = start
                rows.append(r)
                accs.append(1.0 if r["correct_final"] else 0.0)
                hops.append(r["hops_correct"] / L)
                fes.append(r["first_error"] if r["first_error"] is not None else L)
                byt.append(r["transmitted_bytes"])
                sers.append(r["ser_s"]); dess.append(r["des_s"]); tots.append(r["total_s"])
                rejs.append(r["reject"])
                absts.append(1.0 if r["reject"] else 0.0)
            per_len[str(L)] = {
                "n_programs": len(accs), "final_accuracy": float(np.mean(accs)),
                "per_hop_accuracy": float(np.mean(hops)),
                "first_error_mean": float(np.mean(fes)),
                "transmitted_bytes_mean": float(np.mean(byt)),
                "ser_s_mean": float(np.mean(sers)), "des_s_mean": float(np.mean(dess)),
                "total_s_mean": float(np.mean(tots)),
                "reject_program_count": int(sum(1 for x in rejs if x)),
                "abstain_rate": float(np.mean(absts)),
            }
    finally:
        client.close()
    return per_len, rows


def main():
    t_all = time.perf_counter()
    task = make_perm32()
    RAW.mkdir(parents=True, exist_ok=True)
    AGG.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    g3 = {}
    for seed in SEEDS:
        t0 = time.perf_counter()
        modules, cb, train_s = build_system(task, seed)
        ckpt = CKPT_DIR / f"perm32_seed{seed}.npz"
        save_system(ckpt, modules, cb, {"seed": seed, "task": task.name,
            "module_hashes": module_hashes(modules), "repr_id": repr_id_of(cb)})
        programs = make_programs(task, seed)
        conds = [("fp32", "fp32", False), ("fp32_correct", "fp32", True),
                 ("int8", "int8", False), ("int4", "int4", False),
                 ("discrete", "discrete", False)]
        seed_block = {"train_seconds": round(train_s, 2),
                      "repr_id": repr_id_of(cb),
                      "codebook_bytes_fp32": int(cb.nbytes),
                      "payload_bytes_per_hop": {e: payload_size(DIM, e) for e in ("fp32", "int8", "int4", "discrete")},
                      "packet_overhead_bytes": 28, "conditions": {}}
        for name, enc, snap in conds:
            ts = time.perf_counter()
            per_len, rows = eval_condition(task, cb, ckpt, programs, enc, snap)
            seed_block["conditions"][name] = {"per_length": per_len, "seconds": round(time.perf_counter() - ts, 2)}
            (RAW / f"g3_seed{seed}_{name}.json").write_text(json.dumps(
                {"seed": seed, "condition": name, "encoding": enc, "snap": snap,
                 "per_length": per_len, "programs": rows}, indent=1))
        # symbolic baseline exact by construction; record its cost profile alongside
        seed_block["conditions"]["symbolic"] = {"note": "exact lookup, 256B table; cost in G1 block"}
        g3[str(seed)] = seed_block
        print(f"seed {seed}: G3 discrete L1024 acc={seed_block['conditions']['discrete']['per_length']['1024']['final_accuracy']:.3f} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)
    out = {"task": task.name, "lengths": list(LENGTHS), "n_programs_per_length": N_PROGRAMS,
           "seeds": g3, "total_seconds": round(time.perf_counter() - t_all, 2)}
    (AGG / "g3-summary.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {AGG / 'g3-summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
REASONS = ["truncated_packet","bad_magic","unsupported_version","invalid_status","payload_length_mismatch","crc_mismatch","empty_payload","repr_id_mismatch","budget_exceeded","unknown_encoding","missing_codebook","index_out_of_range","invalid_scale","invalid_op_id"]
