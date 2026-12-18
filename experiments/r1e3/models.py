"""R1.E3 models: encoder-free packet-routed computation + baselines.

Every model takes (x, task) and optional `drop` (per-example module availability, 0..1) and
returns (logits, info). `info` carries route ids, module-invocation counts, and (for SCRB) steps.
No model reads the whole sequence with a recurrent encoder except the conventional `gru*`
controls, which exist precisely as the comparison the assignment demands.

Parameter accounting: `total_params(m)` counts all parameters; `active_params(m, task)` counts
parameters that run for ONE example at inference (sparse for PRRT, dense for gru/tied/scrb).
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from data import SPEC

V = lambda task: SPEC[task][0]
C = lambda task: SPEC[task][1]


# --------------------------------------------------------------------------- Variant A: PRRT
class PRRT(nn.Module):
    """Packet-Routed Recurrent Transitions. Modules do the per-symbol state transition."""

    def __init__(self, task, width=24, modules=4, hops=2, router_in="ze", route_mode="learned"):
        super().__init__()
        self.task, self.d, self.M, self.H = task, width, modules, hops
        self.router_in = router_in
        self.route_mode = route_mode   # learned | fixed | random
        self.embed = nn.Embedding(V(task), width)
        self.z0 = nn.Parameter(torch.zeros(width))
        self.pool = nn.ModuleList(nn.GRUCell(width, width) for _ in range(modules))
        rin = width * (2 if router_in == "ze" else 1)
        self.router = nn.Linear(rin, modules)
        self.out = nn.Linear(width, C(task))

    def forward(self, x, task=None, drop=0.0, keep=None):
        n, T = x.shape
        e = self.embed(x)                       # (n, T, d) minimal embedding, no recurrence
        z = self.z0.expand(n, -1)               # learned constant init, NOT sequence-derived
        avail = torch.rand(n, self.M, device=x.device) >= drop
        if keep is not None:
            mask = torch.zeros(self.M, dtype=torch.bool, device=x.device)
            mask[list(keep)] = True
            avail &= mask
        avail[:, 0] |= ~avail.any(1)            # module 0 always available (emergency fallback)
        routes, invocations = [], 0
        for t in range(T):
            et = e[:, t]                                       # (n, d) — batched over n
            for hop in range(self.H):
                if self.route_mode in ("learned", "learned_soft"):
                    rin = torch.cat([z, et], -1) if self.router_in == "ze" else z
                    logits = self.router(rin).masked_fill(~avail, -1e9)
                    probs = logits.softmax(-1)
                    if self.route_mode == "learned_soft":
                        gate = probs                       # soft mixture, no hard selection
                        ids = probs.argmax(-1)             # for accounting only
                    else:
                        ids = logits.argmax(-1)
                        hard = F.one_hot(ids, self.M).to(z.dtype)
                        gate = hard + (probs - probs.detach())   # straight-through
                elif self.route_mode == "random":
                    ids = torch.multinomial(avail.float(), 1).squeeze(1)
                    gate = F.one_hot(ids, self.M).to(z.dtype)
                else:  # fixed round-robin, skipping unavailable
                    order = (torch.arange(self.M, device=x.device) + hop) % self.M
                    ids = order[avail[:, order].long().argmax(1)]
                    gate = F.one_hot(ids, self.M).to(z.dtype)
                if self.training:
                    proposals = [m(z, et) for m in self.pool]   # dense: charge all experts
                    z = (torch.stack(proposals, 1) * gate.unsqueeze(-1)).sum(1)
                else:
                    out = torch.zeros_like(z)                 # sparse: only selected module runs
                    for i, m in enumerate(self.pool):
                        idx = (ids == i).nonzero(as_tuple=True)[0]
                        if idx.numel():
                            v = m(z[idx], et[idx])
                            out = out.index_copy(0, idx, v)
                            invocations += idx.numel()
                    z = out
                routes.append(ids.detach())
        return self.out(z), {"routes": routes, "invocations": invocations, "modules": self.M}


# --------------------------------------------------------------------------- Variant B: SCRB
class SCRB(nn.Module):
    """Shared-weight Cellular Recurrent Blackboard with adaptive depth (learned halting)."""

    def __init__(self, task, width=16, cells=4, tmax=4, eps=0.1):
        super().__init__()
        self.task, self.d, self.K, self.Tmax, self.eps = task, width, cells, tmax, eps
        self.embed = nn.Embedding(V(task), width)
        self.z0 = nn.Parameter(torch.zeros(width))
        self.role = nn.Parameter(torch.zeros(cells, width))     # per-cell role embedding
        self.cell = nn.GRUCell(width, width)                    # SHARED across cells + time
        self.halt = nn.Linear(width, 1)
        self.out = nn.Linear(width, C(task))
        self.ponder = 0.0

    def forward(self, x, task=None, drop=0.0):
        n, T = x.shape
        e = self.embed(x)                       # (n,T,d)
        B = self.z0.expand(n, self.K, -1) + self.role.unsqueeze(0)   # (n,K,d) blackboard
        # Ingest the sequence: one shared cell update per symbol, broadcast symbol to all cells.
        for t in range(T):
            inp = B + e[:, t].unsqueeze(1)      # inject symbol into every cell
            B = self.cell(inp.reshape(n * self.K, -1),
                          B.reshape(n * self.K, -1)).reshape(n, self.K, -1)
        # Adaptive-depth settling: repeated shared passes with learned per-example halting.
        steps = 0
        for _ in range(self.Tmax):
            h = self.cell(B.reshape(n * self.K, -1),
                          B.reshape(n * self.K, -1)).reshape(n, self.K, -1)
            p = torch.sigmoid(self.halt(h.mean(1)))            # (n,1)
            stop = (p > 1 - self.eps).float().unsqueeze(-1)    # (n,1,1)
            B = stop * B + (1 - stop) * h
            steps += 1
            if float(stop.mean()) > 0.999:
                break
        self.ponder = steps / self.Tmax
        return self.out(B.mean(1)), {"steps": steps, "modules": self.K}


# --------------------------------------------------------------------------- Baselines
class GRUEnc(nn.Module):
    """Conventional encoder GRU over the whole sequence + readout (the R1.E2 winner)."""

    def __init__(self, task, width=24):
        super().__init__()
        self.task, self.d = task, width
        self.embed = nn.Embedding(V(task), width)
        self.enc = nn.GRU(width, width, batch_first=True)
        self.out = nn.Linear(width, C(task))

    def forward(self, x, task=None, drop=0.0):
        _, h = self.enc(self.embed(x))
        return self.out(h[0]), {"routes": [], "invocations": 0, "modules": 0}


class Tied(nn.Module):
    """Single shared GRUCell applied per symbol (weight-tied recurrence)."""

    def __init__(self, task, width=24):
        super().__init__()
        self.task, self.d = task, width
        self.embed = nn.Embedding(V(task), width)
        self.z0 = nn.Parameter(torch.zeros(width))
        self.cell = nn.GRUCell(width, width)
        self.out = nn.Linear(width, C(task))

    def forward(self, x, task=None, drop=0.0):
        z = self.z0.expand(x.size(0), -1)
        for t in range(x.size(1)):
            z = self.cell(z, self.embed(x[:, t]))
        return self.out(z), {"routes": [], "invocations": 0, "modules": 0}


class RIM(nn.Module):
    """RIM-like: N private mechanisms, top-k competition, broadcast mix (Goyal et al. 2019)."""

    def __init__(self, task, width=16, mechanisms=4, topk=2):
        super().__init__()
        self.task, self.d, self.N, self.topk = task, width, mechanisms, topk
        self.embed = nn.Embedding(V(task), width)
        self.key = nn.Parameter(torch.zeros(width))
        self.mechs = nn.ModuleList(nn.GRUCell(width, width) for _ in range(mechanisms))
        self.attn = nn.Linear(width, width)
        self.out = nn.Linear(width, C(task))

    def forward(self, x, task=None, drop=0.0):
        n = x.size(0)
        states = [torch.zeros(n, self.d, device=x.device) for _ in range(self.N)]
        for t in range(x.size(1)):
            e = self.embed(x[:, t])
            q = self.attn(e)
            scores = torch.stack([torch.einsum("nd,nd->n", q, self.key.expand_as(s)) for s in states], 1)
            top = scores.topk(self.topk, dim=1).indices
            new = []
            for i, m in enumerate(self.mechs):
                active = (top == i).any(1)
                v = m(states[i], e)
                new.append(torch.where(active.unsqueeze(-1), v, states[i]))
            states = new
            mix = torch.stack(states, 1).mean(1)
            states = [mix for _ in range(self.N)]
        return self.out(mix), {"routes": [], "invocations": 0, "modules": self.N}


# --------------------------------------------------------------------------- registry + accounting
REGISTRY = {"prrt": PRRT, "fixed": PRRT, "random": PRRT, "learned": PRRT,
            "learned_soft": PRRT, "scrb": SCRB, "gru": GRUEnc, "tied": Tied, "rim": RIM}


def build(kind, task, width=24, modules=4, hops=2, seed=0):
    torch.manual_seed(seed)
    if kind in ("prrt", "learned", "learned_soft", "fixed", "random"):
        mode = {"prrt": "learned", "learned": "learned", "learned_soft": "learned_soft",
                "fixed": "fixed", "random": "random"}[kind]
        return PRRT(task, width, modules, hops, route_mode=mode)
    if kind == "scrb":
        return SCRB(task, width, modules, tmax=hops)
    if kind == "gru":
        return GRUEnc(task, width)
    if kind == "tied":
        return Tied(task, width)
    if kind == "rim":
        return RIM(task, width, modules)
    if kind in ("gru_matched", "tied_matched"):
        # size to match PRRT total params at the given width/modules/hops.
        target = total_params(PRRT(task, width, modules, hops, route_mode="learned"))
        base = GRUEnc if kind == "gru_matched" else Tied
        best, bw = None, width
        for w in range(1, width * modules * 4 + 1):
            m = base(task, w)
            if best is None or abs(total_params(m) - target) < abs(total_params(best) - target):
                best, bw = m, w
        return best
    raise ValueError(kind)


def total_params(m):
    return sum(p.numel() for p in m.parameters())


def active_params(m, task):
    """Parameters that run for one example at inference (sparse for PRRT/learned/fixed/random)."""
    if isinstance(m, PRRT):
        d = m.d
        # embed + z0 + router + out + ONE module (GRUCell: 3*d*d + 3*d params... exact below)
        one = sum(p.numel() for p in m.pool[0].parameters())
        return (m.embed.weight.numel() + m.z0.numel() + m.router.weight.numel()
                + m.router.bias.numel() + m.out.weight.numel() + m.out.bias.numel() + one)
    return total_params(m)