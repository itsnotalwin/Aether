from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import runner
from resources import (analytical_accounting, measure_latency, process_memory,
                       serialized_state_bytes, state_dict_bytes)
from runner import (DuplicateRun, ResultStore, ResumeMismatch, SchemaError,
                    atomic_json, config_hash, load_checkpoint, run_one,
                    save_checkpoint, source_digest)


def config(**changes):
    value = {
        "architecture": "learned_soft_soft", "task": "perm_s3",
        "task_version": "r1e4-task-v1", "source_commit": "abc123", "source_digest": "def456",
        "seed": 0, "width": 16, "modules": 4, "hops": 2, "steps": 1200,
        "learning_rate": .003, "batch_size": 32,
        "routing_policy": {"train": "soft", "inference": "soft", "router": "token_state"},
        "quantization": {"name": "none"}, "failure": {"policy": "abstain", "mode": "none"},
        "evaluation_protocol_version": "r1e4-eval-v1",
        "evaluation": {"examples": 1024, "length": 8, "data_seed": 9000},
    }
    value.update(changes)
    return value


class ConfigurationTests(unittest.TestCase):
    def test_every_scientific_field_changes_identity(self):
        baseline = config()
        changes = [
            {"architecture": "fixed"}, {"task": "registers2"}, {"task_version": "v2"},
            {"source_commit": "other"}, {"source_digest": "other"}, {"seed": 1},
            {"width": 24}, {"modules": 3}, {"hops": 1}, {"steps": 3000},
            {"learning_rate": .001}, {"batch_size": 64},
            {"routing_policy": {"train": "hard", "inference": "hard"}},
            {"quantization": {"name": "int8"}}, {"failure": {"policy": "preserve"}},
            {"evaluation_protocol_version": "other"}, {"evaluation": {"examples": 2048}},
        ]
        for change in changes:
            with self.subTest(change=change):
                self.assertNotEqual(config_hash(baseline), config_hash(config(**change)))

    def test_source_digest_tracks_content_not_absolute_path(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("x = 1\n", encoding="utf-8")
            first = source_digest(root)
            self.assertNotIn(str(root), first)
            (root / "a.py").write_text("x = 2\n", encoding="utf-8")
            self.assertNotEqual(first, source_digest(root))


class ResultStoreTests(unittest.TestCase):
    def test_exact_reuse_and_budget_collision(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            store = ResultStore(tmp)
            calls = []
            first = run_one(config(), lambda c: calls.append(1) or {"metrics": {"accuracy": .5}}, store)
            second = run_one(config(), lambda c: calls.append(2) or {"metrics": {"accuracy": .8}}, store)
            self.assertEqual(first, second)
            self.assertEqual(calls, [1])
            self.assertIsNone(store.find(config(steps=3000)))

    def test_atomic_interrupted_write_leaves_no_final_or_temp(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "result.json"
            with mock.patch.object(runner.os, "replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"value": 1})
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_schema_validation(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            (root / "bad.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SchemaError):
                ResultStore(root).find(config())

    def test_duplicate_alias_detected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            store = ResultStore(tmp)
            record = store.save(config(), metrics={"accuracy": 1.0})
            alias = Path(tmp) / "alias.json"
            alias.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(DuplicateRun):
                store.find(config())

    def test_failed_run_is_sanitized_and_complete(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            store = ResultStore(tmp)

            def fail(_):
                raise RuntimeError("bad C:\\Users\\Person\\secret\\file.py")

            record = run_one(config(), fail, store)
            self.assertEqual(record["status"], "failed")
            self.assertNotIn("Person", record["error"])
            self.assertTrue(record["error"])
            report = store.completeness([config(), config(seed=1)])
            self.assertEqual(report["failed"], 1)
            self.assertEqual(report["missing"], 1)

    def test_checkpoint_roundtrip_and_mismatch(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            expected = model.weight.detach().clone()
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, config(steps=400), model, optimizer, 200)
            with torch.no_grad():
                model.weight.zero_()
            step = load_checkpoint(path, config(steps=400), model, optimizer)
            self.assertEqual(step, 200)
            self.assertTrue(torch.equal(model.weight, expected))
            with self.assertRaises(ResumeMismatch):
                load_checkpoint(path, config(steps=800), model, optimizer)


    def test_checkpoint_persists_independent_data_generator(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            gen = torch.Generator().manual_seed(1234)
            _ = torch.rand(3, generator=gen)
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(path, config(steps=400), model, optimizer, 200,
                            data_generator=gen)
            expected = torch.rand(2, generator=gen)
            resumed = torch.Generator().manual_seed(999)
            step = load_checkpoint(path, config(steps=400), model, optimizer,
                                   data_generator=resumed)
            self.assertEqual(step, 200)
            self.assertTrue(torch.equal(torch.rand(2, generator=resumed), expected))


class ResourceTests(unittest.TestCase):
    def test_latency_memory_and_storage(self):
        tensor = torch.ones(16, 16)
        latency = measure_latency(lambda: tensor @ tensor, warmup=1, iterations=5, batch_size=16)
        self.assertEqual(len(latency["latency_ms_samples"]), 5)
        self.assertGreater(latency["latency_ms_p95"], 0)
        memory = process_memory()
        self.assertIsNotNone(memory["rss_bytes"])
        self.assertGreater(memory["rss_bytes"], 0)
        model = torch.nn.Linear(4, 2)
        self.assertGreater(state_dict_bytes(model), 0)
        self.assertGreater(serialized_state_bytes(model), state_dict_bytes(model))

    def test_analytical_and_measured_are_distinct(self):
        model = torch.nn.GRUCell(4, 4)
        model.width = 4
        info = {"expert_evaluations": torch.tensor([4, 4]),
                "recurrent_updates": torch.tensor([4, 4])}
        result = analytical_accounting(model, info, 2, 2, 3, training=True)
        self.assertEqual(result["gru_transition_macs"], 8 * 6 * 16)
        self.assertIn("estimated_dense_training_macs_with_backward", result)
        self.assertEqual(result["measurement_type"], "analytical_estimate")


if __name__ == "__main__":
    unittest.main()
