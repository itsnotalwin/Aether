"""R1.E3 single experiment runner: one (kind, task, seed). Writes one JSON row.

Exploratory by default. No weights saved. Deterministic per (kind, task, seed).
"""
import argparse, json, time, platform
from pathlib import Path
try:
    import resource
    def _peak_kb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
except Exception:  # Windows fallback
    def _peak_kb(): return 0
import torch
import torch.nn.functional as F
from data import generate, majority, SPEC
from models import build, total_params, active_params

EVAL_LENGTHS = (8, 16, 32, 64, 128)


@torch.no_grad()
def evaluate(m, task, length, seed, drop=0.0, n=512):
    m.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 700000)
        rng = torch.Generator().manual_seed(seed)
        x, y = generate(task, n, length, rng)
        logits, info = m(x, drop=drop)
        acc = float((logits.argmax(-1) == y).float().mean())
        counts = torch.zeros(info.get("modules", 0), dtype=torch.long)
        for ids in info.get("routes", []):
            counts += torch.bincount(ids.cpu(), minlength=len(counts))
        ent = 0.0
        if counts.sum() > 0:
            p = counts.float() / counts.sum()
            ent = float(-(p * p.clamp_min(1e-12).log()).sum() / torch.tensor(float(len(counts))).log())
        return {"accuracy": acc, "majority": majority(task, y), "n": n,
                "route_counts": counts.tolist(), "route_entropy": ent,
                "invocations": int(info.get("invocations", 0)),
                "steps": info.get("steps")}


def run(kind, task, seed, a):
    torch.manual_seed(seed)
    m = build(kind, task, a.width, a.modules, a.hops, seed)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    rng = torch.Generator().manual_seed(seed + 10000)
    # tiny-batch overfit gate (16 fixed examples) — must roughly solve; recorded, not gating.
    over = None
    if a.overfit:
        torch.manual_seed(1)
        ox, oy = generate(task, 16, 5, torch.Generator().manual_seed(17))
        for _ in range(300):
            m.train(); lo, _ = m(ox); loss = F.cross_entropy(lo, oy)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lo, _ = m(ox); over = float((lo.argmax(-1) == oy).float().mean())
        torch.manual_seed(seed)
        m = build(kind, task, a.width, a.modules, a.hops, seed)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    start = time.perf_counter()
    peak0 = _peak_kb()
    for step in range(a.steps):
        m.train()
        L = 4 + step % 5
        x, y = generate(task, a.batch, L, rng)
        logits, info = m(x, drop=a.dropout if kind in ("learned", "fixed", "random") else 0.0)
        loss = F.cross_entropy(logits, y)
        if kind == "scrb":
            loss = loss + 0.01 * m.ponder
        opt.zero_grad(); loss.backward(); opt.step()
    elapsed = time.perf_counter() - start
    peak = _peak_kb()
    row = {"kind": kind, "task": task, "seed": seed, "config": vars(a),
           "parameters": total_params(m), "active_parameters": active_params(m, task),
           "train_seconds": elapsed, "train_examples": a.steps * a.batch,
           "last_loss": float(loss.detach()), "overfit_acc": over,
           "peak_rss_kb": peak, "torch": torch.__version__, "python": platform.python_version(),
           "tests": {}}
    for L in EVAL_LENGTHS:
        row["tests"][f"L{L}"] = evaluate(m, task, L, 400000 + seed + L)
        if kind in ("learned", "fixed", "random"):
            row["tests"][f"L{L}_d25"] = evaluate(m, task, L, 400000 + seed + L, 0.25)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True)
    p.add_argument("--task", required=True, choices=list(SPEC))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--modules", type=int, default=4)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--overfit", type=int, default=1)
    p.add_argument("--output", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.steps, a.batch, a.width, a.modules, a.hops = 3, 8, 8, 2, 1
    torch.set_num_threads(1)
    row = run(a.kind, a.task, a.seed, a)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"status": "exploratory", "row": row}
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: row[k] for k in ("kind", "task", "seed", "parameters",
          "active_parameters", "train_seconds", "overfit_acc")}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()