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


if __name__ == "__main__":
    unittest.main()
