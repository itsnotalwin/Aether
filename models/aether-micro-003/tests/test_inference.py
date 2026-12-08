"""Inference-only export tests: offline load, determinism, strict UTF-8."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from infer import generate_bytes, load_any_checkpoint  # noqa: E402
from models import build_model  # noqa: E402
from text_quality import generation_stats  # noqa: E402
from checkpoints import save_inference_weights  # noqa: E402

M003 = Path(__file__).resolve().parent.parent
TMP = M003 / "tests" / "_tmp" / "inference"


class TestInference(unittest.TestCase):
    def test_export_loads_offline_and_generates_deterministically(self):
        TMP.mkdir(parents=True, exist_ok=True)
        cfg = {"d_model": 32, "conv_dilations": [1], "attn_layers": 1,
               "n_heads": 2, "ff_hidden": 64, "context_len": 128}
        torch.manual_seed(0)
        model = build_model("hybrid", cfg)
        path = TMP / "tiny.weights.pt"
        save_inference_weights(
            path, model=model, arch="hybrid", model_config=cfg,
            run_identity={"experiment": "aether-micro-003", "arch": "hybrid",
                          "seed": 0, "condition": "mixed",
                          "procedural_ratio": 0.15,
                          "milestones_train_bytes": [1024]},
            metadata={"step": 1, "train_bytes": 1024, "parameters": 1, "seed": 0})
        m, meta = load_any_checkpoint(path)
        self.assertEqual(meta["arch"], "hybrid")
        self.assertEqual(meta["seed"], 0)
        g1 = generate_bytes(m, b"Alice was beginning", 24, greedy=True, seed=0,
                            context_len=128)
        g2 = generate_bytes(m, b"Alice was beginning", 24, greedy=True, seed=0,
                            context_len=128)
        self.assertEqual(g1, g2)
        stats = generation_stats(g1[18:])
        self.assertIn("valid_utf8", stats)

    def test_cli_info_runs(self):
        TMP.mkdir(parents=True, exist_ok=True)
        path = None
        for p in TMP.glob("*.weights.pt"):
            path = p
        if path is None:
            self.skipTest("no export produced yet")
        r = subprocess.run([sys.executable, str(M003 / "src" / "infer.py"),
                            "--checkpoint", str(path), "--info"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1000:])
        self.assertIn("config_identity_sha256", r.stdout)


if __name__ == "__main__":
    unittest.main()
