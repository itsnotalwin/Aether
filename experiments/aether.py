"""AETHER-0 local pilot: procedural modular arithmetic; no network or corpus."""
import argparse, json, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

P = 11

def batch(n, length, rng, device):
    # Task 0: sum mod P. Task 1: alternating sum mod P.
    x = torch.randint(P, (n, length), generator=rng)
    task = torch.randint(2, (n,), generator=rng)
    sign = torch.where(torch.arange(length) % 2 == 0, 1, -1)
    y = torch.where(task == 0, x.sum(1), (x * sign).sum(1)) % P
    return x.to(device), task.to(device), y.to(device)

class Model(nn.Module):
    def __init__(self, kind, width=64, modules=8, hops=4):
        super().__init__()
        self.kind, self.hops, self.modules = kind, hops, modules
        self.embed = nn.Embedding(P, width)
        self.task = nn.Embedding(2, width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.out = nn.Linear(width, P)
        if kind == 'mlp':
            self.core = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        elif kind == 'tied':
            self.core = nn.GRUCell(width, width)
        else:
            self.pool = nn.ModuleList(nn.GRUCell(width, width) for _ in range(modules))
            if kind == 'learned': self.router = nn.Linear(width, modules)

    def forward(self, x, task, drop=0.0):
        _, h = self.encoder(self.embed(x), self.task(task).unsqueeze(0))
        z = h[0]
        routes = []
        if self.kind == 'mlp': return self.out(z + self.core(z)), routes
        if self.kind == 'tied':
            for _ in range(self.hops): z = self.core(z, z)
            return self.out(z), routes
        n = x.size(0)
        mask = torch.rand(n, self.modules, device=x.device) >= drop
        mask[:, 0] |= ~mask.any(1)
        states = [torch.zeros_like(z) for _ in self.pool]
        for hop in range(self.hops):
            if self.kind == 'learned':
                logits = self.router(z).masked_fill(~mask, -1e9)
                probs = logits.softmax(-1)
                ids = logits.argmax(-1)
                hard = F.one_hot(ids, self.modules).to(z.dtype)
                gate = hard + (probs - probs.detach())
            elif self.kind == 'random':
                ids = torch.multinomial(mask.float(), 1).squeeze(1)
                gate = F.one_hot(ids, self.modules).to(z.dtype)
            else:
                # Round-robin, skipping unavailable modules.
                order = (torch.arange(self.modules, device=x.device) + hop) % self.modules
                ids = order[mask[:, order].long().argmax(1)]
                gate = F.one_hot(ids, self.modules).to(z.dtype)
            routes.append(ids.detach())
            if self.training and self.kind == 'learned':
                # Dense straight-through training scaffold: charge all experts.
                proposals = [m(z, s) for m, s in zip(self.pool, states)]
                z = (torch.stack(proposals, 1) * gate.unsqueeze(-1)).sum(1)
                states = [torch.where(hard[:, i:i+1].bool(), v, s) for i, (v, s) in enumerate(zip(proposals, states))]
            else:
                # Actual sparse execution; no inactive expert forward calls.
                out = torch.zeros_like(z)
                for i, m in enumerate(self.pool):
                    idx = (ids == i).nonzero(as_tuple=True)[0]
                    if idx.numel():
                        v = m(z[idx], states[i][idx])
                        out = out.index_copy(0, idx, v)
                        states[i] = states[i].index_copy(0, idx, v)
                z = out
        return self.out(z), routes

@torch.no_grad()
def evaluate(model, seed, length, device, drop=0.0):
    model.eval()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    hits, total = 0, 0
    counts = torch.zeros(model.modules, dtype=torch.long)
    for _ in range(8):
        x, t, y = batch(128, length, rng, device)
        logits, routes = model(x, t, drop)
        hits += int((logits.argmax(-1) == y).sum()); total += len(y)
        for ids in routes: counts += torch.bincount(ids.cpu(), minlength=model.modules)
    return {'accuracy': hits / total, 'n': total, 'route_counts': counts.tolist()}

def run(args, kind, seed):
    random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    rng = torch.Generator().manual_seed(seed)
    m = Model(kind, args.width, args.modules, args.hops).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    start = time.perf_counter()
    for step in range(args.steps):
        m.train(); x, t, y = batch(args.batch, 4 + step % 5, rng, device)
        logits, _ = m(x, t, args.dropout)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    if device.type == 'cuda': torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {'kind': kind, 'seed': seed, 'parameters': sum(p.numel() for p in m.parameters()),
              'train_seconds': elapsed, 'train_examples': args.steps * args.batch,
              'last_loss': float(loss.detach()), 'id': evaluate(m, 100000 + seed, 8, device),
              'ood': evaluate(m, 200000 + seed, 12, device)}
    if kind in ('fixed', 'random', 'learned'):
        result['dropout_25'] = evaluate(m, 200000 + seed, 12, device, 0.25)
    if args.output:
        path = Path(args.output); path.mkdir(parents=True, exist_ok=True)
        torch.save({'model': m.state_dict(), 'optimizer': opt.state_dict(), 'rng': rng.get_state(), 'config': vars(args), 'kind': kind, 'seed': seed}, path / f'{kind}-{seed}.pt')
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100); p.add_argument('--batch', type=int, default=32)
    p.add_argument('--width', type=int, default=64); p.add_argument('--modules', type=int, default=8)
    p.add_argument('--hops', type=int, default=4); p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0]); p.add_argument('--kinds', nargs='+', choices=['mlp','tied','fixed','random','learned'], default=['mlp','tied','fixed','random','learned'])
    p.add_argument('--device', default='cpu'); p.add_argument('--output', default='runs/pilot')
    args = p.parse_args()
    if min(args.steps,args.batch,args.width,args.modules,args.hops) < 1 or not 0 <= args.dropout < 1: p.error('positive sizes and dropout in [0,1) required')
    torch.set_num_threads(1)
    results = [run(args, kind, seed) for seed in args.seeds for kind in args.kinds]
    payload = {'status': 'pilot_not_budget_matched', 'torch': torch.__version__, 'config': vars(args), 'results': results}
    if args.output:
        Path(args.output, 'results.json').write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))

if __name__ == '__main__': main()
