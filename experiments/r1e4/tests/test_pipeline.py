"""Gate A pipeline tests: smoke training, overfit gate, exact resume equivalence."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train as pipeline
from models import build_model
from runner import ResultStore, load_checkpoint
from tasks import get_task


def _params_hash_like(model_a, model_b):
    return all(torch.equal(p, q) for p, q in
               zip(model_a.state_dict().values(), model_b.state_dict().values()))


class PipelineSmokeTests(unittest.TestCase):
    def test_smoke_train_returns_eval_block(self):
        config = pipeline.make_config("gru", "perm_s3", 0, steps=5, width=16)
        out = pipeline.train_run(config)
        self.assertEqual(len(out["metrics"]["loss_trace"]), 5)
        self.assertGreaterEqual(out["metrics"]["accuracy"], 0.0)
        self.assertLessEqual(out["metrics"]["accuracy"], 1.0)
        self.assertEqual(out["resources"]["torch_threads"], 1)

    def test_tiny_batch_overfit_gate(self):
        result = pipeline.overfit_check("perm_s3", "gru", steps=300)
        self.assertGreaterEqual(result["final_accuracy"], 0.99)
        self.assertLess(result["final_loss"], result["initial_loss"])


class ResumeEquivalenceTests(unittest.TestCase):
    def test_interrupted_training_matches_uninterrupted_bitwise(self):
        config = pipeline.make_config("gru", "perm_s3", 0, steps=12, width=16,
                                      batch_size=32, lr=0.003)
        spec = get_task("perm_s3")

        def load_at(path):
            model = build_model("gru", spec, width=16, modules=4, hops=2)
            optimizer = optim.AdamW(model.parameters(), lr=0.003)
            load_checkpoint(path, config, model, optimizer)
            return model

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tmp = Path(tmp)
            full = pipeline.train_run(config, checkpoint_path=tmp / "full.pt")
            pipeline.train_run(config, checkpoint_path=tmp / "part.pt",
                               max_steps_this_call=5, checkpoint_every=1)
            resumed = pipeline.train_run(config, resume_from=tmp / "part.pt",
                                         checkpoint_path=tmp / "resumed.pt")
            self.assertEqual(resumed["metrics"]["resumed_from_step"], 5)
            self.assertTrue(_params_hash_like(load_at(tmp / "full.pt"),
                                              load_at(tmp / "resumed.pt")))
            self.assertEqual(full["metrics"]["loss_last"],
                             resumed["metrics"]["loss_last"])
            self.assertEqual(full["metrics"]["accuracy"],
                             resumed["metrics"]["accuracy"])

    def test_random_routing_resume_bitwise(self):
        """Stage C v2: bitwise resume must also hold for stochastic routing."""
        config = pipeline.make_config("random", "routing", 1, steps=12, width=16,
                                      modules=4, hops=2, batch_size=32, lr=0.003)
        spec = get_task("routing")

        def load_at(path):
            model = build_model("random", spec, width=16, modules=4, hops=2)
            optimizer = optim.AdamW(model.parameters(), lr=0.003)
            load_checkpoint(path, config, model, optimizer)
            return model

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tmp = Path(tmp)
            full = pipeline.train_run(config, checkpoint_path=tmp / "full.pt")
            pipeline.train_run(config, checkpoint_path=tmp / "part.pt",
                               max_steps_this_call=5, checkpoint_every=1)
            resumed = pipeline.train_run(config, resume_from=tmp / "part.pt",
                                         checkpoint_path=tmp / "resumed.pt")
            self.assertEqual(resumed["metrics"]["resumed_from_step"], 5)
            self.assertTrue(_params_hash_like(load_at(tmp / "full.pt"),
                                              load_at(tmp / "resumed.pt")))
            self.assertEqual(full["metrics"]["loss_last"],
                             resumed["metrics"]["loss_last"])
            self.assertEqual(full["metrics"]["accuracy"],
                             resumed["metrics"]["accuracy"])

    def test_evaluation_does_not_perturb_training(self):
        """Eval routing/data draws must not alter subsequent training draws."""
        config = pipeline.make_config("random", "routing", 2, steps=8, width=16,
                                      modules=4, hops=2, batch_size=32, lr=0.003)
        spec = get_task("routing")
        model = build_model("random", spec, width=16, modules=4, hops=2)
        routing_gen = torch.Generator().manual_seed(2 + pipeline.ROUTING_SEED_OFFSET)
        model.set_routing_generator(routing_gen)
        model.train()
        torch.rand(3, generator=routing_gen)  # advance training stream
        state_before = routing_gen.get_state()
        block = pipeline.evaluate(model, "routing", 32, 8,
                                  pipeline.eval_seed(2, 8),
                                  routing_seed=2 + pipeline.EVAL_ROUTING_SEED_OFFSET + 8000,
                                  num_classes=spec.num_classes, return_counts=True)
        self.assertEqual(block["length"], 8)
        self.assertTrue(torch.equal(routing_gen.get_state(), state_before))
        self.assertIs(model.routing_generator, routing_gen)

    def test_screen_config_shape(self):
        config = pipeline.make_screen_config("gru", "registers2", 0)
        self.assertEqual(config["evaluation"]["lengths"], [8, 16, 32, 64, 128])
        self.assertEqual(config["evaluation"]["examples_per_length"], 1024)
        self.assertEqual(config["width"], 16)
        self.assertEqual(config["steps"], 400)

    def test_nonfinite_loss_recorded_failed(self):
        """A non-finite loss must fail the run, never complete it (Stage C v2)."""
        config = pipeline.make_config("gru", "perm_s3", 0, steps=8, width=16,
                                      lr=1e9)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            store = ResultStore(Path(tmp) / "raw")
            record = pipeline.run_one(
                config,
                lambda c: pipeline.train_run(c), store)
            self.assertEqual(record["status"], "failed")
            self.assertIn("NonFiniteLoss", record.get("error", ""))


class StageDBudgetTests(unittest.TestCase):
    def test_budget_config_shape(self):
        config = pipeline.make_budget_config("gru_pm", 3, source_commit="test")
        self.assertEqual(config["condition"], "gru_pm")
        self.assertEqual(config["architecture"], "gru")
        self.assertEqual(config["width"], 33)
        self.assertEqual(config["steps"], 1600)
        self.assertEqual(config["training"]["budget_checkpoints"], [400, 800, 1600])
        self.assertEqual(config["evaluation"]["lengths"], [8, 16, 32, 64, 128])
        self.assertEqual(config["evaluation"]["examples_per_length"], 1024)
        self.assertEqual(config["task"], "registers2")

    def test_parameter_matched_counts(self):
        """Stage D: width-33 GRU/Tied2 must land within 5% of the 7492 target."""
        spec = get_task("registers2")
        for kind, width, expected in [("gru", 33, 7507), ("tied2", 33, 7507),
                                      ("gru", 16, 2016), ("tied2", 16, 2016),
                                      ("learned_soft_soft", 16, 7492),
                                      ("fixed", 16, 6912), ("uniform_dense", 16, 6912)]:
            model = build_model(kind, spec, width=width, modules=4, hops=2)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected,
                             f"{kind} w{width}")
        self.assertLessEqual(abs(7507 - 7492) / 7492, 0.05)

    def test_uniform_dense_semantics(self):
        """Uniform mixture: no router, dense execution, equal weights, grads to all."""
        spec = get_task("registers2")
        model = build_model("uniform_dense", spec, width=16, modules=4, hops=2)
        self.assertIsNone(model.router)
        self.assertIsNone(model.router_projection)
        model.train()
        x = torch.randint(0, spec.vocab_size, (4, 6))
        logits, info = model(x)
        self.assertEqual(int(info["expert_evaluations"].sum()), 4 * 6 * 2 * 4)
        self.assertFalse(info["sparse_inference"])
        gates, _ids, _valid, hard = model._route(
            model.emb(x[:, 0]), torch.zeros(4, 16),
            torch.ones(4, 4, dtype=torch.bool), 0, 0, True)
        self.assertFalse(hard)
        self.assertTrue(torch.allclose(gates, torch.full_like(gates, 0.25)))
        import torch.nn.functional as F
        F.cross_entropy(logits, torch.randint(0, spec.num_classes, (4,))).backward()
        for block in model.blocks:
            self.assertIsNotNone(block.weight_ih.grad)

    def test_budget_eval_does_not_perturb_trajectory(self):
        """Stage D: intermediate budget evaluation must not alter training."""
        def short_cfg(checkpoints):
            cfg = pipeline.make_budget_config("learned_soft_soft", 1,
                                              source_commit="test")
            cfg["steps"] = 12
            cfg["training"]["budget_checkpoints"] = checkpoints
            cfg["evaluation"]["examples_per_length"] = 32
            return cfg

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tmp = Path(tmp)
            plain = pipeline.train_run(short_cfg([]),
                                       checkpoint_path=tmp / "plain.pt")
            with_eval = pipeline.train_run(short_cfg([5]),
                                           checkpoint_path=tmp / "eval.pt")
            self.assertEqual(plain["metrics"]["loss_last"],
                             with_eval["metrics"]["loss_last"])
            self.assertEqual(sorted(with_eval["metrics"]["budgets"].keys()),
                             ["12", "5"])
            self.assertIn("hard_inference_by_length",
                          with_eval["metrics"]["budgets"]["5"])
            spec = get_task("registers2")

            def load_at(path, cfg):
                model = build_model("learned_soft_soft", spec, width=16,
                                    modules=4, hops=2)
                optimizer = optim.AdamW(model.parameters(), lr=0.003)
                load_checkpoint(path, cfg, model, optimizer)
                return model

            self.assertTrue(_params_hash_like(
                load_at(tmp / "plain.pt", short_cfg([])),
                load_at(tmp / "eval.pt", short_cfg([5]))))

    def test_hard_inference_from_soft_checkpoint_sparse(self):
        """Hard override on a soft-trained model must execute sparsely."""
        cfg = pipeline.make_budget_config("learned_soft_soft", 0,
                                          source_commit="test")
        cfg["steps"] = 6
        cfg["training"]["budget_checkpoints"] = []
        cfg["evaluation"]["examples_per_length"] = 32
        out = pipeline.train_run(cfg)
        soft_inv = out["metrics"]["budgets"]["6"][
            "expert_invocations_inference_total"]
        hard_inv = out["metrics"]["budgets"]["6"][
            "hard_inference_invocations_total"]
        self.assertGreater(soft_inv, 0)
        self.assertLess(hard_inv, soft_inv)


if __name__ == "__main__":
    unittest.main()
