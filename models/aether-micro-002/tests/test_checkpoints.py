"""Checkpoint reliability tests: atomicity, weights-only safety, resume."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from checkpoints import (  # noqa: E402
    load_inference_weights,
    load_training_checkpoint,
    save_inference_weights,
    save_training_checkpoint,
)
from models import build_model  # noqa: E402

M002_DIR = Path(__file__).resolve().parent.parent
TMP_ROOT = M002_DIR / "tests" / "_tmp"


def _fresh_tmp(tag: str) -> Path:
    p = TMP_ROOT / tag
    p.mkdir(parents=True, exist_ok=True)
    return p


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        self.identity = {
            "experiment": "aether-micro-002", "arch": "micro1",
            "model_config": {"d_model": 32, "conv_kernel": 9},
            "context_len": 32, "batch_size": 4, "seed": 0,
            "milestones_train_bytes": [1000],
        }

    def _tiny_model_opt(self):
        m = build_model("micro1", {"d_model": 32, "conv_kernel": 9})
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        return m, opt

    def test_weights_only_export_is_safe_and_optimizer_free(self):
        d = _fresh_tmp("weights")
        m, _ = self._tiny_model_opt()
        path = d / "export.weights.pt"
        save_inference_weights(path, model=m, arch="micro1",
                               model_config={"d_model": 32, "conv_kernel": 9},
                               metadata={"step": 3, "train_bytes": 100})
        payload = load_inference_weights(path)  # weights_only=True inside
        self.assertEqual(payload["format"], "aether-m002-inference-v1")
        self.assertNotIn("optimizer_state", payload)
        self.assertNotIn("stream_cursor", payload)
        self.assertIn("state_dict", payload)

    def test_training_checkpoint_identity_and_atomic(self):
        d = _fresh_tmp("training")
        m, opt = self._tiny_model_opt()
        path = d / "ckpt.pt"
        save_training_checkpoint(
            path, model=m, optimizer=opt, arch="micro1",
            model_config={"d_model": 32, "conv_kernel": 9},
            run_identity=self.identity, step=5, train_bytes=100, seed=0,
            stream_cursor=None, metrics={"loss": 1.0},
            best_val_bits_per_byte=3.5,
        )
        self.assertTrue(path.exists())
        self.assertEqual(list(d.glob("*.tmp")), [], "temp file leaked")
        payload = load_training_checkpoint(path, expected_identity=self.identity,
                                           expected_arch="micro1")
        self.assertEqual(payload["step"], 5)
        bad = dict(self.identity)
        bad["seed"] = 99
        with self.assertRaises(ValueError):
            load_training_checkpoint(path, expected_identity=bad)

    def test_resume_equivalence_end_to_end(self):
        """Uninterrupted fixture run == staged run resumed from last.pt."""
        d = _fresh_tmp("resume")
        py = sys.executable
        train = M002_DIR / "src" / "train.py"
        common = [py, str(train), "--arch", "micro1", "--seed", "0",
                  "--fixture", "--config", str(M002_DIR / "config.json"),
                  "--train-bytes", "163840", "--milestones", "163840"]
        full = d / "full"
        r = subprocess.run(common + ["--out", str(full)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:] + r.stdout[-1000:])
        staged = d / "staged"
        r = subprocess.run(common + ["--out", str(staged), "--stop-after-steps", "8"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:] + r.stdout[-1000:])
        last = staged / "last.pt"
        self.assertTrue(last.exists())
        r = subprocess.run(common + ["--out", str(staged), "--resume", str(last)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:] + r.stdout[-1000:])
        sf = json.loads((full / "summary.json").read_text(encoding="utf-8"))
        ss = json.loads((staged / "summary.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(sf["final_metrics"]["val_bits_per_byte"],
                               ss["final_metrics"]["val_bits_per_byte"], places=5)
        self.assertAlmostEqual(sf["last_train_loss"], ss["last_train_loss"], places=5)


if __name__ == "__main__":
    unittest.main()
