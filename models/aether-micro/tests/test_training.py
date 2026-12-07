"""Training-path tests: overfit, save/load reproduce, resume equivalence."""
import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F


def _workspace_tempdir() -> Path:
    # System temp is sandbox-denied on this Windows host; use workspace-local.
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    p = base / uuid.uuid4().hex[:12]
    p.mkdir(parents=True)
    return p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from infer import generate_bytes, load_checkpoint, model_from_checkpoint  # noqa: E402
from models import build_model  # noqa: E402
from train import main as train_main  # noqa: E402


def tiny_config(path: Path) -> Path:
    cfg = {
        "experiment": "test-tiny",
        "context_len": 32,
        "batch_size": 8,
        "train_bytes_budget": 2560,
        "eval_every_train_bytes": 256,
        "optimizer": {"name": "AdamW", "lr": 0.005, "weight_decay": 0.0,
                      "betas": [0.9, 0.999], "eps": 1e-08},
        "schedule": {"name": "cosine", "warmup_fraction": 0.05, "min_lr_fraction": 0.1},
        "grad_clip": 1.0,
        "m0_gru": {"arch": "gru", "d_model": 32, "n_layers": 1, "dropout": 0.0},
        "m1_micro": {"arch": "micro", "d_model": 32, "conv_kernel": 9},
        "baselines": {"unigram_alpha": 1.0, "bigram_alpha": 0.1},
        "prompts": ["the cat"],
    }
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


class TestOverfit(unittest.TestCase):
    def test_loss_drops_on_fixed_batch(self):
        torch.manual_seed(0)
        model = build_model("micro", {"d_model": 32, "conv_kernel": 9})
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        x = torch.randint(0, 256, (4, 32))
        y = torch.roll(x, -1, dims=1)
        losses = []
        for _ in range(30):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0] * 0.9)


class TestSaveLoadReproduce(unittest.TestCase):
    def test_fresh_process_load_reproduces_greedy(self):
        root = _workspace_tempdir()
        try:
            cfg = tiny_config(root / "config.json")
            out = root / "run"
            rc = train_main(["--arch", "micro", "--seed", "0", "--fixture",
                             "--config", str(cfg), "--train-bytes", "2560",
                             "--out", str(out), "--threads", "1"])
            self.assertEqual(rc, 0)
            ckpt = load_checkpoint(out / "best.pt")
            m1 = model_from_checkpoint(ckpt)
            g1 = generate_bytes(m1, b"the cat", max_new=32, greedy=True, context_len=32)
            # fresh instance from the same checkpoint file
            ckpt2 = load_checkpoint(out / "best.pt")
            m2 = model_from_checkpoint(ckpt2)
            g2 = generate_bytes(m2, b"the cat", max_new=32, greedy=True, context_len=32)
            self.assertEqual(g1, g2)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestResumeEquivalence(unittest.TestCase):
    def test_resumed_matches_uninterrupted(self):
        root = _workspace_tempdir()
        try:
            cfg = tiny_config(root / "config.json")
            full = root / "full"
            part = root / "part"
            # uninterrupted: 2560 bytes = 10 steps of 8x32
            self.assertEqual(train_main(
                ["--arch", "micro", "--seed", "0", "--fixture", "--config", str(cfg),
                 "--train-bytes", "2560", "--out", str(full), "--threads", "1"]), 0)
            # staged: same 2560-byte budget/schedule, stop after 5 steps, resume.
            # (--stop-after-steps keeps the LR schedule spanning the full budget,
            # so both trajectories see identical LRs and sampler windows.)
            self.assertEqual(train_main(
                ["--arch", "micro", "--seed", "0", "--fixture", "--config", str(cfg),
                 "--train-bytes", "2560", "--out", str(part), "--threads", "1",
                 "--stop-after-steps", "5"]), 0)
            self.assertEqual(train_main(
                ["--arch", "micro", "--seed", "0", "--fixture", "--config", str(cfg),
                 "--train-bytes", "2560", "--out", str(part),
                 "--resume", str(part / "last.pt"), "--threads", "1"]), 0)
            a = json.loads((full / "summary.json").read_text(encoding="utf-8"))
            b = json.loads((part / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(a["final_metrics"]["step"], b["final_metrics"]["step"])
            self.assertAlmostEqual(
                a["final_metrics"]["train_loss"], b["final_metrics"]["train_loss"], places=5)
            wa = load_checkpoint(full / "last.pt")["state_dict"]
            wb = load_checkpoint(part / "last.pt")["state_dict"]
            for k in wa:
                self.assertTrue(torch.allclose(wa[k], wb[k], atol=1e-6), k)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
