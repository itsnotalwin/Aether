"""Checkpoint reliability: weights-only safety, identity, exact resume."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from checkpoints import (  # noqa: E402
    config_identity, load_inference_weights, load_training_checkpoint,
    save_inference_weights, save_training_checkpoint,
)
from models import build_model  # noqa: E402

M003 = Path(__file__).resolve().parent.parent
TMP = M003 / "tests" / "_tmp"


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        self.identity = {"experiment": "aether-micro-003", "arch": "hybrid",
                         "model_config": {"d_model": 32}, "context_len": 32,
                         "batch_size": 4, "seed": 0, "condition": "mixed",
                         "procedural_ratio": 0.15,
                         "milestones_train_bytes": [1024]}
        self.model = build_model("hybrid", {"d_model": 32, "conv_dilations": [1],
                                            "attn_layers": 1, "n_heads": 2,
                                            "ff_hidden": 64, "context_len": 32})
        self.model_config = {"d_model": 32, "conv_dilations": [1],
                             "attn_layers": 1, "n_heads": 2, "ff_hidden": 64,
                             "context_len": 32}

    def test_weights_only_export_is_safe_and_carries_identity(self):
        TMP.mkdir(parents=True, exist_ok=True)
        path = TMP / "export.weights.pt"
        save_inference_weights(path, model=self.model, arch="hybrid",
                               model_config=self.model_config,
                               run_identity=self.identity,
                               metadata={"step": 4, "train_bytes": 1024,
                                         "seed": 0, "parameters": 1})
        payload = load_inference_weights(path)  # uses weights_only=True
        self.assertNotIn("optimizer_state", payload)
        self.assertEqual(payload["config_identity_sha256"],
                         config_identity(self.identity))
        self.assertEqual(payload["metadata"]["seed"], 0)
        self.assertEqual(payload["run_identity"]["condition"], "mixed")

    def test_training_checkpoint_identity_validation(self):
        TMP.mkdir(parents=True, exist_ok=True)
        path = TMP / "ckpt.pt"
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        save_training_checkpoint(
            path, model=self.model, optimizer=opt, arch="hybrid",
            model_config=self.model_config, run_identity=self.identity,
            step=4, train_bytes=1024, seed=0, stream_cursor=None,
            metrics={"x": 1}, best_val_bits_per_byte=4.0)
        payload = load_training_checkpoint(path, expected_identity=self.identity,
                                           expected_arch="hybrid")
        self.assertEqual(payload["step"], 4)
        bad = dict(self.identity)
        bad["condition"] = "natural"
        with self.assertRaises(ValueError):
            load_training_checkpoint(path, expected_identity=bad)

    def test_resume_equivalence_end_to_end_mixed(self):
        py = sys.executable
        train = M003 / "src" / "train.py"
        common = [py, str(train), "--arch", "hybrid", "--condition", "mixed",
                  "--seed", "0", "--fixture", "--train-bytes", "163840",
                  "--milestones", "163840", "--threads", "2"]
        full = TMP / "resume_full"
        staged = TMP / "resume_staged"
        r = subprocess.run(common + ["--out", str(full)], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        r = subprocess.run(common + ["--out", str(staged),
                                     "--stop-after-steps", "20"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        r = subprocess.run(common + ["--out", str(staged), "--resume",
                                     str(staged / "last.pt")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        sf = json.loads((full / "summary.json").read_text(encoding="utf-8"))
        ss = json.loads((staged / "summary.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(sf["final_metrics"]["val_bits_per_byte"],
                               ss["final_metrics"]["val_bits_per_byte"], places=5)
        self.assertAlmostEqual(sf["last_train_loss"], ss["last_train_loss"],
                               places=5)


if __name__ == "__main__":
    unittest.main()
