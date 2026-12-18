"""R1.E3 ablation + specialization runner: train once, evaluate under many conditions.

Conditions per (kind, task, seed):
  - clean (drop=0)
  - per-example availability drop in {0.25,0.5,0.75}
  - fixed whole-module removal: keep only module 0 (remove 75%); keep modules {0,1} (remove 50%)
  - complete unavailability (drop=1.0 -> emergency fallback only)
  - specialization: route counts by operation (for tasks with an op stream), per-module
    ablation (zero each module's contribution), module duplication.
Writes one JSON per (kind,task,seed) to results/ablate_*.json. No weights saved.
"""
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from data import generate, majority, SPEC
from models import build, total_params, active_params, PRRT

HERE = Path(__file__).parent
RES = HERE / "results"


@torch.no_grad()
def eval_acc(m, task, L, seed, drop=0.0, keep=None, n=512):
    m.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 900000)
        rng = torch.Generator().manual_seed(seed)
        x, y = generate(task, n, L, rng)
        if keep is not None and isinstance(m, PRRT):
            # force only `keep` modules available by monkeypatching avail via drop+mask
            logits, info = m(x, drop=drop, keep=keep)
        else:
            logits, info = m(x, drop=drop)
        return float((logits.argmax(-1) == y).float().mean())


def run(kind, task, seed, a):
    torch.manual_seed(seed)
    m = build(kind, task, a.width, a.modules, a.hops, seed)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    rng = torch.Generator().manual_seed(seed + 10000)
    for step in range(a.steps):
        m.train()
        L = 4 + step % 5
        x, y = generate(task, a.batch, L, rng)
        logits, info = m(x, drop=a.dropout if kind in ("learned", "fixed", "random", "learned_soft") else 0.0)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    row = {"kind": kind, "task": task, "seed": seed, "parameters": total_params(m),
           "active_parameters": active_params(m, task), "cond": {}}
    L = 32
    row["cond"]["clean"] = eval_acc(m, task, L, 500000 + seed)
    for d in (0.25, 0.5, 0.75):
        row["cond"][f"per_example_d{int(d*100)}"] = eval_acc(m, task, L, 500000 + seed, drop=d)
    row["cond"]["complete_unavail"] = eval_acc(m, task, L, 500000 + seed, drop=1.0)
    if isinstance(m, PRRT):
        # fixed whole-module removal via keep mask
        row["cond"]["keep_mod0"] = eval_acc(m, task, L, 500000 + seed, keep=[0])
        row["cond"]["keep_mod01"] = eval_acc(m, task, L, 500000 + seed, keep=[0, 1])
        # per-module ablation: zero out each module's output by keeping all-but-one
        for i in range(a.modules):
            keep = [j for j in range(a.modules) if j != i]
            row["cond"][f"without_mod{i}"] = eval_acc(m, task, L, 500000 + seed, keep=keep)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--modules", type=int, default=4)
    p.add_argument("--hops", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    row = run(a.kind, a.task, a.seed, a)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"status": "exploratory", "row": row}, indent=2))
    print(json.dumps(row["cond"], indent=2))


if __name__ == "__main__":
    main()