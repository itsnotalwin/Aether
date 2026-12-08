"""Corrected R1.E4 neural architectures.

Routing modes are explicit: learned_soft_soft, learned_hard_hard (straight-through
categorical estimator), and learned_soft_hard (a deliberate mismatch control).
The RIM class is RIM-inspired, not an exact reproduction: it implements null-token
input competition, per-mechanism GRUs, hard top-k with STE selection gradients,
exact inactive-state preservation, and communication from all states to active receivers.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _mask_logits(scores, available):
    return scores.masked_fill(~available, -1e9)


def _skip_unavailable(nominal, available):
    """First cyclically available module, including nominal; -1 iff none."""
    b, m = available.shape
    ids = torch.full((b,), -1, dtype=torch.long, device=available.device)
    remaining = torch.ones(b, dtype=torch.bool, device=available.device)
    for offset in range(m):
        candidate = (nominal + offset) % m
        ok = remaining & available.gather(1, candidate[:, None]).squeeze(1)
        ids = torch.where(ok, candidate, ids)
        remaining &= ~ok
    return ids


def _availability(avail, b: int, t: int, h: int, m: int, device):
    if avail is None:
        return torch.ones((b, t, h, m), dtype=torch.bool, device=device)
    avail = avail.to(device=device, dtype=torch.bool)
    if avail.ndim == 2 and tuple(avail.shape) == (b, m):
        return avail[:, None, None, :].expand(b, t, h, m)
    if avail.ndim == 3 and tuple(avail.shape) == (b, t, m):
        return avail[:, :, None, :].expand(b, t, h, m)
    if avail.ndim == 4 and tuple(avail.shape) == (b, t, h, m):
        return avail
    raise ValueError(f"availability must be (B,M), (B,T,M) or (B,T,H,M), got {tuple(avail.shape)}")


class PRRT(nn.Module):
    def __init__(self, spec, width=24, modules=4, hops=2, route_mode="learned",
                 train_routing="soft", inference_routing="soft", router_input="token_state",
                 router_kind="linear", failure_policy="abstain", seed=0, **_):
        super().__init__()
        self.width, self.modules, self.hops = width, modules, hops
        self.route_mode = route_mode
        self.train_routing, self.inference_routing = train_routing, inference_routing
        self.failure_policy = failure_policy
        self.router_input = router_input
        self.emb = nn.Embedding(spec.vocab_size, width)
        self.blocks = nn.ModuleList(nn.GRUCell(width, width) for _ in range(modules))
        if route_mode == "learned":
            if router_kind == "mlp":
                self.router = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, modules))
                router_dim = width
            else:
                router_dim = width
                self.router = nn.Linear(width, modules)
            self.router_projection = nn.Linear(2 * width if router_input == "token_state" else width,
                                               router_dim, bias=False)
        else:
            self.router = None
            self.router_projection = None
        self.head = nn.Linear(width, spec.num_classes)
        self.route_entropy = None
        # Dedicated RNG for stochastic (random) routing. None => legacy global
        # RNG behaviour; the training pipeline always attaches a seeded
        # generator so routing draws never consume the global stream.
        self.routing_generator = None

    def set_routing_generator(self, generator):
        """Attach the dedicated RNG used for stochastic routing draws."""
        self.routing_generator = generator

    def _scores(self, token, state):
        if self.router_input == "token_state":
            value = torch.cat((token, state), dim=-1)
        elif self.router_input == "token":
            value = token
        elif self.router_input == "state":
            value = state
        elif self.router_input == "zeros":
            value = torch.zeros_like(token)
        else:
            raise ValueError(self.router_input)
        projected = self.router_projection(value)
        return self.router(projected)

    def _route(self, token, state, available, t, h, training, token_id=None):
        b, m = available.shape
        mode = self.route_mode
        routing = self.train_routing if training else self.inference_routing
        soft = self._scores(token, state) if mode == "learned" else torch.zeros(b, m, device=state.device)
        weights = F.softmax(_mask_logits(soft, available), dim=-1) * available
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        valid = available.any(-1)
        if mode == "learned" and routing == "soft":
            ids = weights.argmax(-1)
            return weights, ids, valid, False
        if mode == "learned":
            ids = _mask_logits(soft, available).argmax(-1)
            hard = F.one_hot(ids, m).to(weights.dtype)
            # Straight-through categorical estimator: exact hard forward, soft gradient.
            gates = hard + weights - weights.detach()
            return gates, ids, valid, True
        if mode == "uniform":
            # Stage D uniform-dense control: fixed equal weights over available
            # modules; every available module executes (dense), no randomness.
            ids = weights.argmax(-1)
            return weights, ids, valid, False
        if mode == "fixed":
            nominal = torch.full((b,), (t * self.hops + h) % m, dtype=torch.long, device=state.device)
            ids = _skip_unavailable(nominal, available)
        elif mode == "deterministic":
            # Deterministic routing uses the actual integer token identifier at the
            # current sequence position (never an embedding coordinate).
            if token_id is None:
                raise ValueError("deterministic routing requires token_id")
            nominal = (token_id.to(torch.long) * (h + 1) + t * self.hops + h) % m
            ids = _skip_unavailable(nominal, available)
        elif mode == "random":
            draws = (torch.rand(b, m, device=state.device, generator=self.routing_generator)
                     if self.routing_generator is not None
                     else torch.rand(b, m, device=state.device))
            ids = draws.masked_fill(~available, -1).argmax(-1)
        else:
            raise ValueError(mode)
        ids = torch.where(valid, ids, torch.zeros_like(ids))
        gates = F.one_hot(ids, m).to(weights.dtype) * valid[:, None]
        return gates, ids, valid, True

    def forward(self, x, availability=None, failure_policy: Optional[str] = None,
                routing: Optional[str] = None, return_trace=False):
        b, t_count = x.shape
        avail = _availability(availability, b, t_count, self.hops, self.modules, x.device)
        state = torch.zeros(b, self.width, device=x.device)
        failed = torch.zeros(b, dtype=torch.bool, device=x.device)
        fallback = torch.zeros_like(failed)
        policy = failure_policy or self.failure_policy
        if policy not in {"abstain", "preserve"}:
            raise ValueError("failure_policy must be abstain or preserve")
        invocations = torch.zeros(b, dtype=torch.long, device=x.device)
        touched = torch.zeros(b, self.modules, dtype=torch.bool, device=x.device)
        traces, gates_trace = [], []
        old_train_routing, old_inference_routing = self.train_routing, self.inference_routing
        if routing is not None:
            # Explicit test/evaluation override, restored before return.
            if self.training:
                self.train_routing = routing
            else:
                self.inference_routing = routing
        try:
            for t in range(t_count):
                token = self.emb(x[:, t])
                for h in range(self.hops):
                    active = ~failed if policy == "abstain" else torch.ones_like(failed)
                    available = avail[:, t, h, :] & active[:, None]
                    valid = available.any(-1)
                    newly_failed = active & ~valid
                    fallback |= newly_failed
                    gates, ids, valid, hard = self._route(token,
                                                          state, available, t, h, self.training,
                                                          token_id=x[:, t])
                    soft_inference = self.route_mode == "learned" and not hard
                    candidates = []
                    for m, cell in enumerate(self.blocks):
                        # ST hard training needs all candidates for its gradient. Hard inference
                        # executes selected rows only; soft modes execute every available row.
                        if self.training and self.route_mode == "learned" and hard:
                            rows = available[:, m]
                        elif hard:
                            rows = (ids == m) & valid
                        else:
                            rows = available[:, m]
                        candidate = torch.zeros_like(state)
                        if rows.any():
                            out = cell(token[rows], state[rows])
                            candidate = candidate.index_copy(0, rows.nonzero(as_tuple=False).squeeze(1), out)
                            invocations += rows.to(torch.long)
                            touched[:, m] |= rows
                        candidates.append(candidate)
                    candidate_stack = torch.stack(candidates, dim=1)
                    update = (gates[:, :, None] * candidate_stack).sum(1)
                    state = torch.where(valid[:, None], update, state)
                    failed |= newly_failed
                    if return_trace:
                        traces.append(ids.detach().cpu())
                        gates_trace.append(gates.detach().cpu())
            logits = self.head(state)
            if policy == "abstain":
                logits = logits.masked_fill(failed[:, None], 0)
            service = ~failed if policy == "abstain" else torch.ones_like(failed)
            info = {
                "failed": failed, "fallback": fallback, "service_available": service,
                "expert_evaluations": invocations, "recurrent_updates": invocations.clone(),
                "distinct_modules_touched": touched,
                "routing": self.train_routing if self.training else self.inference_routing,
                "dense_training": bool(self.training and self.route_mode == "learned"),
                "sparse_inference": bool(hard),
                "routes": traces, "gates": gates_trace,
            }
            return logits, info
        finally:
            self.train_routing, self.inference_routing = old_train_routing, old_inference_routing


class RecurrentControl(nn.Module):
    def __init__(self, kind, spec, width=24, hops=1, **_):
        super().__init__()
        self.kind, self.width, self.hops = kind, width, hops
        self.emb = nn.Embedding(spec.vocab_size, width)
        self.head = nn.Linear(width, spec.num_classes)
        if kind == "gru":
            self.recurrent = nn.GRU(width, width, batch_first=True)
        else:
            self.cell = nn.GRUCell(width, width)

    def forward(self, x, **_):
        b, t = x.shape
        embedded = self.emb(x)
        if self.kind == "gru":
            _, state = self.recurrent(embedded)
            state = state[-1]
            transitions = t
        else:
            state = torch.zeros(b, self.width, device=x.device)
            for i in range(t):
                for _ in range(self.hops):
                    state = self.cell(embedded[:, i], state)
            transitions = t * self.hops
        info = {"recurrent_updates": torch.full((b,), transitions, dtype=torch.long),
                "expert_evaluations": torch.full((b,), transitions, dtype=torch.long),
                "service_available": torch.ones(b, dtype=torch.bool),
                "failed": torch.zeros(b, dtype=torch.bool)}
        return self.head(state), info


class SCRB(nn.Module):
    def __init__(self, spec, width=24, modules=4, hops=4, act=False, simple=False,
                 communication="independent", time_constant=0.01, **_):
        super().__init__()
        self.width, self.cells, self.max_steps = width, modules, hops
        self.act, self.simple, self.communication = act, simple, communication
        self.time_constant = time_constant
        self.emb = nn.Embedding(spec.vocab_size, width)
        self.cell = nn.GRUCell(width, width)
        self.head = nn.Linear(width, spec.num_classes)
        self.message = nn.Linear(width, width, bias=False) if communication != "independent" else None
        self.halt = nn.Linear(width, 1) if act else None

    def _candidate(self, state, inp, rows):
        selected = state[rows]
        if self.simple:
            candidate = self.cell(inp[rows], selected)
        else:
            flat = selected.reshape(-1, self.width)
            repeated = inp[rows, None, :].expand(-1, self.cells, -1).reshape(-1, self.width)
            candidate = self.cell(repeated, flat).reshape(len(selected), self.cells, self.width)
            if self.communication == "local":
                candidate = candidate + self.message(torch.roll(candidate, 1, dims=1))
            elif self.communication == "global":
                message = self.message(candidate.mean(1, keepdim=True))
                candidate = candidate + message
            elif self.communication != "independent":
                raise ValueError(self.communication)
        return candidate

    def forward(self, x, **_):
        b = len(x)
        inp = self.emb(x).mean(1)
        shape = (b, self.width) if self.simple else (b, self.cells, self.width)
        state = torch.zeros(shape, device=x.device)
        if not self.act:
            rows = torch.ones(b, dtype=torch.bool, device=x.device)
            for _ in range(self.max_steps):
                state = self._candidate(state, inp, rows)
            readout = state if self.simple else state.mean(1)
            depth = torch.full((b,), float(self.max_steps), device=x.device)
            info = {"actual_depth": depth, "expected_depth": depth,
                    "ponder_loss": torch.zeros((), device=x.device),
                    "communication": self.communication, "final_state": state,
                    "recurrent_updates": depth.to(torch.long) * (1 if self.simple else self.cells),
                    "expert_evaluations": depth.to(torch.long) * (1 if self.simple else self.cells),
                    "service_available": torch.ones(b, dtype=torch.bool),
                    "failed": torch.zeros(b, dtype=torch.bool)}
            return self.head(readout), info

        cumulative = torch.zeros(b, device=x.device)
        updates = torch.zeros(b, device=x.device)
        remainders = torch.zeros(b, device=x.device)
        readout = torch.zeros(b, self.width, device=x.device)
        running = torch.ones(b, dtype=torch.bool, device=x.device)
        for step in range(self.max_steps):
            if not running.any():
                break
            candidate = torch.zeros_like(state)
            candidate = candidate.index_copy(0, running.nonzero(as_tuple=False).squeeze(1),
                                             self._candidate(state, inp, running))
            mean_state = candidate if self.simple else candidate.mean(1)
            probability = torch.zeros(b, device=x.device)
            probability = probability.index_copy(0, running.nonzero(as_tuple=False).squeeze(1),
                                                 torch.sigmoid(self.halt(mean_state[running]).squeeze(-1)))
            old_cumulative = cumulative
            newly_halted = running & (((old_cumulative + probability) >= 1 - self.time_constant) |
                                      (step == self.max_steps - 1))
            continuing = running & ~newly_halted
            remainder = 1 - old_cumulative
            weights = torch.where(continuing, probability, torch.zeros_like(probability))
            weights = torch.where(newly_halted, remainder, weights)
            readout = readout + weights[:, None] * mean_state
            state = torch.where(running.reshape((-1,) + (1,) * (state.ndim - 1)), candidate, state)
            cumulative = cumulative + weights
            updates = updates + running.to(updates.dtype)
            remainders = torch.where(newly_halted, remainder, remainders)
            running = running & ~newly_halted
        expected = updates + remainders
        info = {"actual_depth": updates, "expected_depth": expected,
                "ponder_loss": expected.mean(), "remainder": remainders,
                "communication": self.communication, "final_state": state,
                "recurrent_updates": updates.to(torch.long) * (1 if self.simple else self.cells),
                "expert_evaluations": updates.to(torch.long) * (1 if self.simple else self.cells),
                "service_available": torch.ones(b, dtype=torch.bool),
                "failed": torch.zeros(b, dtype=torch.bool)}
        return self.head(readout), info


class RIMInspired(nn.Module):
    """Lightweight RIM-inspired control; see module docstring and ARCHITECTURE.md."""
    def __init__(self, spec, width=24, modules=4, top_k=2, communication=True,
                 selection_gradient="ste", **_):
        super().__init__()
        if not 1 <= top_k <= modules:
            raise ValueError("top_k must be in 1..modules")
        self.width, self.modules, self.top_k = width, modules, top_k
        self.communication_enabled = communication
        self.selection_gradient = selection_gradient
        self.emb = nn.Embedding(spec.vocab_size, width)
        self.cells = nn.ModuleList(nn.GRUCell(width, width) for _ in range(modules))
        d = width
        self.in_query = nn.Parameter(torch.empty(modules, width, d))
        self.in_key = nn.Parameter(torch.empty(modules, width, d))
        self.in_value = nn.Parameter(torch.empty(modules, width, width))
        for p in (self.in_query, self.in_key, self.in_value):
            nn.init.xavier_uniform_(p)
        self.comm_query = nn.Parameter(torch.empty(modules, width, width))
        self.comm_key = nn.Parameter(torch.empty(modules, width, width))
        self.comm_value = nn.Parameter(torch.empty(modules, width, width))
        self.comm_out = nn.Parameter(torch.empty(modules, width, width))
        for p in (self.comm_query, self.comm_key, self.comm_value, self.comm_out):
            nn.init.xavier_uniform_(p)
        self.head = nn.Linear(width, spec.num_classes)

    def forward(self, x, forced_active=None, initial_state=None, **_):
        b, t_count = x.shape
        if initial_state is None:
            state = torch.zeros(b, self.modules, self.width, device=x.device)
        else:
            if initial_state.shape != (b, self.modules, self.width):
                raise ValueError("initial_state must be (B,M,W)")
            state = initial_state.clone()
        relevances, actives = [], []
        for t in range(t_count):
            embedded = self.emb(x[:, t])
            query = torch.einsum("bmw,mwd->bmd", state, self.in_query)
            key = torch.einsum("bw,mwd->bmd", embedded, self.in_key)
            real_logit = (query * key).sum(-1) / math.sqrt(self.width)
            attention = F.softmax(torch.stack((torch.zeros_like(real_logit), real_logit), -1), -1)
            relevance = attention[:, :, 1]
            if forced_active is None:
                indices = relevance.topk(self.top_k, dim=1).indices
                hard = torch.zeros_like(relevance).scatter(1, indices, 1.0)
            else:
                hard = forced_active.to(device=x.device, dtype=relevance.dtype)
                if hard.shape != relevance.shape:
                    raise ValueError("forced_active must be (B,M)")
                if not bool(((hard.sum(1) == self.top_k)).all()):
                    raise ValueError("forced_active must activate exactly top_k mechanisms")
            gate = hard + relevance - relevance.detach() if self.selection_gradient == "ste" else hard
            value = torch.einsum("bw,mwv->bmv", embedded, self.in_value)
            read = relevance[:, :, None] * value
            candidates = torch.stack([cell(read[:, m], state[:, m])
                                      for m, cell in enumerate(self.cells)], dim=1)
            base = gate[:, :, None] * candidates + (1 - gate[:, :, None]) * state
            if self.communication_enabled:
                q = torch.einsum("bmw,mwd->bmd", base, self.comm_query)
                k = torch.einsum("bmw,mwd->bmd", base, self.comm_key)
                v = torch.einsum("bmw,mwd->bmd", base, self.comm_value)
                scores = torch.einsum("bmd,bjd->bmj", q, k) / math.sqrt(self.width)
                weights = F.softmax(scores, dim=-1)
                message = torch.einsum("bmj,bjd->bmd", weights, v)
                delta = torch.einsum("bmd,mdw->bmw", message, self.comm_out)
                next_state = base + gate[:, :, None] * delta
            else:
                next_state = base
            # gate is exactly 0/1 in forward under STE: inactive state is bit-preserved.
            state = next_state
            relevances.append(relevance)
            actives.append(hard)
        info = {"relevance": relevances, "active": actives,
                "recurrent_updates": sum(a.sum(1).to(torch.long) for a in actives),
                "expert_evaluations": torch.full((b,), t_count * self.modules, dtype=torch.long),
                "selection_estimator": self.selection_gradient, "final_state": state,
                "service_available": torch.ones(b, dtype=torch.bool),
                "failed": torch.zeros(b, dtype=torch.bool)}
        return self.head(state.mean(1)), info


def build_model(kind, spec, width=24, modules=4, hops=2, **kwargs):
    if kind in {"learned_soft_soft", "learned"}:
        return PRRT(spec, width, modules, hops, "learned", "soft", "soft", **kwargs)
    if kind == "learned_hard_hard":
        return PRRT(spec, width, modules, hops, "learned", "hard", "hard", **kwargs)
    if kind == "learned_soft_hard":
        return PRRT(spec, width, modules, hops, "learned", "soft", "hard", **kwargs)
    if kind == "uniform_dense":
        return PRRT(spec, width, modules, hops, "uniform", "soft", "soft", **kwargs)
    if kind in {"fixed", "random", "deterministic"}:
        return PRRT(spec, width, modules, hops, kind, "hard", "hard", **kwargs)
    if kind in {"tied1", "tied2"}:
        return RecurrentControl(kind, spec, width, hops=1 if kind == "tied1" else 2, **kwargs)
    if kind == "gru":
        return RecurrentControl(kind, spec, width, **kwargs)
    if kind == "scrb_fixed":
        return SCRB(spec, width, modules, hops=hops, act=False, **kwargs)
    if kind == "scrb_simple":
        return SCRB(spec, width, modules, hops=hops, act=False, simple=True, **kwargs)
    if kind == "scrb_act":
        return SCRB(spec, width, modules, hops=hops, act=True, **kwargs)
    if kind == "rim":
        return RIMInspired(spec, width, modules, **kwargs)
    raise KeyError(kind)


def total_params(model):
    return sum(p.numel() for p in model.parameters())


REGISTRY = ("learned_soft_soft", "learned_hard_hard", "learned_soft_hard", "fixed",
            "random", "deterministic", "uniform_dense", "tied1", "tied2", "gru", "rim",
            "scrb_fixed", "scrb_act", "scrb_simple")
