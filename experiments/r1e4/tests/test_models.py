from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import PRRT, RIMInspired, build_model, total_params


def spec(v=8, c=2):
    return SimpleNamespace(vocab_size=v, num_classes=c)


class ConstantCell(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value, dtype=torch.float32), requires_grad=False)

    def forward(self, inp, state):
        return self.value.repeat(len(inp), 1)


class RoutingSemanticsTests(unittest.TestCase):
    def controlled(self, kind):
        model = build_model(kind, spec(v=4, c=2), width=2, modules=2, hops=1,
                            router_input="zeros")
        model.blocks[0] = ConstantCell([1.0, 0.0])
        model.blocks[1] = ConstantCell([0.0, 1.0])
        with torch.no_grad():
            model.head.weight.copy_(torch.eye(2))
            model.head.bias.zero_()
            model.router.bias.copy_(torch.tensor([0.0, 1.0]))
        return model.eval()

    def test_soft_inference_is_weighted_mixture_not_argmax(self):
        model = self.controlled("learned_soft_soft")
        x = torch.zeros(3, 2, dtype=torch.long)
        logits, info = model(x, return_trace=True)
        p = torch.softmax(torch.tensor([0.0, 1.0]), 0)
        expected = torch.stack((p[0], p[1])).repeat(3, 1)
        self.assertTrue(torch.allclose(logits, expected, atol=1e-6), (logits, expected))
        self.assertEqual(info["expert_evaluations"].tolist(), [4, 4, 4])

    def test_soft_hard_and_hard_hard_select_only_max_at_inference(self):
        for kind in ("learned_soft_hard", "learned_hard_hard"):
            model = self.controlled(kind)
            logits, info = model(torch.zeros(3, 2, dtype=torch.long))
            self.assertTrue(torch.equal(logits, torch.tensor([[0.0, 1.0]]).repeat(3, 1)))
            self.assertEqual(info["expert_evaluations"].tolist(), [2, 2, 2])

    def test_soft_and_straight_through_router_gradients(self):
        for kind in ("learned_soft_soft", "learned_hard_hard"):
            model = build_model(kind, spec(), width=4, modules=3, hops=2)
            model.train()
            logits, _ = model(torch.randint(8, (4, 5), generator=torch.Generator().manual_seed(3)))
            logits.square().mean().backward()
            grads = [p.grad for p in model.router.parameters()]
            self.assertTrue(any(g is not None and float(g.abs().sum()) > 0 for g in grads), kind)

    def test_deterministic_route_uses_current_token_id_not_embedding(self):
        model = build_model("deterministic", spec(v=8, c=2), width=4, modules=4, hops=1).eval()
        x = torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7], [2, 2, 3, 4]])
        with torch.no_grad():
            _, info = model(x, return_trace=True)
        routes = info["routes"]
        for t, r in enumerate(routes):
            expected = ((x[:, t].long() + t) % 4).tolist()
            self.assertEqual(r.tolist(), expected, t)
        with torch.no_grad():
            model.emb.weight.add_(10.0)
            _, info2 = model(x, return_trace=True)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(routes, info2["routes"])))

    def test_fixed_visits_every_module_and_skips_unavailable(self):
        model = build_model("fixed", spec(), width=4, modules=4, hops=2).eval()
        _, info = model(torch.zeros(1, 8, dtype=torch.long), return_trace=True)
        routes = torch.cat(info["routes"])
        self.assertEqual(torch.bincount(routes, minlength=4).tolist(), [4, 4, 4, 4])
        available = torch.tensor([[False, False, True, False]])
        _, info = model(torch.zeros(1, 8, dtype=torch.long), availability=available, return_trace=True)
        self.assertTrue(torch.equal(torch.cat(info["routes"]), torch.full((16,), 2)))

    def test_no_modules_abstain_and_preserve(self):
        for kind in ("learned_soft_soft", "fixed", "random"):
            model = build_model(kind, spec(), width=4, modules=4, hops=2).eval()
            x = torch.zeros(3, 5, dtype=torch.long)
            none = torch.zeros(3, 4, dtype=torch.bool)
            logits, info = model(x, availability=none)
            self.assertTrue(info["failed"].all())
            self.assertFalse(info["service_available"].any())
            self.assertEqual(int(info["expert_evaluations"].sum()), 0)
            self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
            logits, info = model(x, availability=none, failure_policy="preserve")
            self.assertTrue(info["fallback"].all())
            self.assertTrue(info["service_available"].all())
            self.assertTrue(torch.isfinite(logits).all())

    def test_removal_during_sequence_latches_abstention(self):
        model = build_model("learned_soft_soft", spec(), width=4, modules=3, hops=2).eval()
        available = torch.ones(2, 6, 3, dtype=torch.bool)
        available[0, 2:] = False
        available[1, 4:] = False
        _, info = model(torch.zeros(2, 6, dtype=torch.long), availability=available)
        self.assertTrue(info["failed"].all())
        self.assertEqual(info["expert_evaluations"].tolist(), [12, 24])

    def test_gradient_flow_with_partial_masks(self):
        model = build_model("learned_soft_soft", spec(), width=4, modules=4)
        available = torch.ones(3, 4, dtype=torch.bool)
        available[0, 0] = False
        available[1] = False
        available[2, 2:] = False
        logits, info = model(torch.ones(3, 4, dtype=torch.long), availability=available)
        logits.square().mean().backward()
        self.assertTrue(info["failed"].tolist() == [False, True, False])
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


class RecurrentControlTests(unittest.TestCase):
    def test_tied_depth_is_explicit(self):
        x = torch.zeros(3, 7, dtype=torch.long)
        for kind, transitions in (("tied1", 7), ("tied2", 14), ("gru", 7)):
            model = build_model(kind, spec(), width=4)
            _, info = model(x)
            self.assertEqual(info["recurrent_updates"].tolist(), [transitions] * 3)

    def test_independent_module_parameters(self):
        model = build_model("fixed", spec(), width=4, modules=4)
        pointers = [p.data_ptr() for p in model.blocks.parameters()]
        self.assertEqual(len(pointers), len(set(pointers)))
        self.assertGreater(total_params(model), total_params(build_model("tied2", spec(), width=4)))


class RIMTests(unittest.TestCase):
    def crafted(self):
        model = RIMInspired(spec(v=2, c=2), width=2, modules=2, top_k=1, communication=False).eval()
        with torch.no_grad():
            model.in_query.copy_(torch.eye(2).repeat(2, 1, 1))
            model.in_key.copy_(torch.eye(2).repeat(2, 1, 1))
            model.emb.weight.copy_(torch.eye(2))
        return model

    def test_input_changes_competition_and_selection(self):
        model = self.crafted()
        initial = torch.eye(2).unsqueeze(0)
        _, a = model(torch.tensor([[0]]), initial_state=initial)
        _, b = model(torch.tensor([[1]]), initial_state=initial)
        self.assertNotEqual(float(a["relevance"][0][0, 0]), float(b["relevance"][0][0, 0]))
        self.assertNotEqual(int(a["active"][0].argmax()), int(b["active"][0].argmax()))

    def test_inactive_states_preserved_with_communication(self):
        model = RIMInspired(spec(), width=4, modules=4, top_k=2, communication=True).eval()
        initial = torch.randn(3, 4, 4, generator=torch.Generator().manual_seed(9))
        forced = torch.tensor([[1, 0, 1, 0]]).repeat(3, 1)
        _, info = model(torch.randint(8, (3, 2)), forced_active=forced, initial_state=initial)
        final = info["final_state"]
        self.assertTrue(torch.equal(final[:, 1], initial[:, 1]))
        self.assertTrue(torch.equal(final[:, 3], initial[:, 3]))

    def test_selection_parameters_receive_ste_gradients(self):
        model = RIMInspired(spec(), width=4, modules=4, top_k=2, communication=True)
        initial = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(2))
        logits, info = model(torch.randint(8, (2, 3)), initial_state=initial)
        relevance = info["relevance"][0]
        relevance.retain_grad()
        logits.square().mean().backward()
        self.assertIsNotNone(relevance.grad)
        self.assertGreater(float(relevance.grad.abs().sum()), 0)
        self.assertGreater(float(model.in_query.grad.abs().sum()), 0)
        self.assertGreater(float(model.in_key.grad.abs().sum()), 0)

    def test_inactive_memory_is_read_only_source(self):
        model = RIMInspired(spec(), width=3, modules=2, top_k=1, communication=True).eval()
        forced = torch.tensor([[1.0, 0.0]])
        initial = torch.zeros(1, 2, 3)
        _, zero = model(torch.tensor([[1]]), forced_active=forced, initial_state=initial)
        changed = initial.clone()
        changed[0, 1] = torch.tensor([1.0, 2.0, 3.0])
        _, nonzero = model(torch.tensor([[1]]), forced_active=forced, initial_state=changed)
        self.assertFalse(torch.allclose(zero["final_state"][0, 0], nonzero["final_state"][0, 0]))
        self.assertTrue(torch.equal(nonzero["final_state"][0, 1], changed[0, 1]))


class SCRBTests(unittest.TestCase):
    def test_fixed_simple_and_communication(self):
        x = torch.randint(8, (3, 5), generator=torch.Generator().manual_seed(1))
        _, fixed = build_model("scrb_fixed", spec(), width=4, modules=3, hops=4)(x)
        _, simple = build_model("scrb_simple", spec(), width=4, modules=3, hops=4)(x)
        self.assertEqual(fixed["actual_depth"].tolist(), [4.0] * 3)
        self.assertEqual(fixed["recurrent_updates"].tolist(), [12] * 3)
        self.assertEqual(simple["recurrent_updates"].tolist(), [4] * 3)
        independent = build_model("scrb_fixed", spec(), width=4, modules=3, hops=2, communication="independent")
        local = build_model("scrb_fixed", spec(), width=4, modules=3, hops=2, communication="local")
        local.load_state_dict(independent.state_dict(), strict=False)
        self.assertFalse(torch.allclose(independent(x)[0], local(x)[0]))

    def test_act_halting_loss_has_gradient_and_per_example_accounting(self):
        class PassCell(nn.Module):
            def forward(self, inp, state):
                return inp + state

        model = build_model("scrb_act", spec(), width=4, modules=3, hops=5)
        model.cell = PassCell()
        with torch.no_grad():
            model.emb.weight.zero_()
            model.emb.weight[1, 0] = 1.0
            model.emb.weight[2, 0] = 10.0
            model.halt.weight.zero_()
            model.halt.weight[0, 0] = 1.0
            model.halt.bias.zero_()
        x = torch.tensor([[0, 0], [1, 1], [2, 2]])
        logits, info = model(x)
        self.assertTrue((info["actual_depth"] >= 1).all())
        self.assertTrue((info["actual_depth"] <= 5).all())
        self.assertTrue(torch.equal(info["actual_depth"], info["actual_depth"].floor()))
        self.assertEqual(info["actual_depth"].tolist(), [2.0, 2.0, 1.0])
        info["ponder_loss"].backward()
        self.assertIsNotNone(model.halt.weight.grad)
        self.assertGreater(float(model.halt.weight.grad.abs().sum()), 0)

    def test_already_halted_states_do_not_update(self):
        model = build_model("scrb_act", spec(), width=3, modules=2, hops=5).eval()
        with torch.no_grad():
            model.halt.bias.fill_(20.0)  # halt on first iteration
        _, info = model(torch.randint(8, (2, 4)))
        self.assertEqual(info["actual_depth"].tolist(), [1.0, 1.0])
        self.assertTrue(torch.isfinite(info["final_state"]).all())


if __name__ == "__main__":
    unittest.main()
