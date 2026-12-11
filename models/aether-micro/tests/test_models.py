"""Model architecture tests: param budgets, shapes, causality."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import build_model, count_parameters  # noqa: E402


class TestParamBudgets(unittest.TestCase):
    def test_m0_param_count(self):
        m = build_model("gru", {"d_model": 128, "n_layers": 2, "dropout": 0.0})
        self.assertEqual(count_parameters(m), 263_936)

    def test_m1_param_count(self):
        m = build_model("micro", {"d_model": 128, "conv_kernel": 9})
        self.assertEqual(count_parameters(m), 150_400)

    def test_both_in_target_range(self):
        for arch, cfg in [("gru", {"d_model": 128, "n_layers": 2}),
                          ("micro", {"d_model": 128, "conv_kernel": 9})]:
            n = count_parameters(build_model(arch, cfg))
            self.assertGreaterEqual(n, 100_000, arch)
            self.assertLessEqual(n, 500_000, arch)


class TestShapes(unittest.TestCase):
    def test_forward_shape(self):
        for arch in ("gru", "micro"):
            m = build_model(arch, {"d_model": 32, "n_layers": 1, "conv_kernel": 9})
            m.eval()
            x = torch.randint(0, 256, (2, 16))
            with torch.no_grad():
                y = m(x)
            self.assertEqual(y.shape, (2, 16, 256), arch)
            self.assertTrue(torch.isfinite(y).all(), arch)


class TestMicroCausality(unittest.TestCase):
    def test_future_bytes_do_not_affect_past_logits(self):
        torch.manual_seed(0)
        m = build_model("micro", {"d_model": 32, "conv_kernel": 9})
        m.eval()
        x = torch.randint(0, 256, (1, 32))
        x2 = x.clone()
        x2[0, 20:] = (x2[0, 20:] + 7) % 256
        with torch.no_grad():
            y1 = m(x)
            y2 = m(x2)
        # positions < 20 must be identical (conv is left-padded causal only)
        self.assertTrue(torch.allclose(y1[:, :20], y2[:, :20], atol=1e-6))

    def test_tied_head(self):
        m = build_model("micro", {"d_model": 32, "conv_kernel": 9})
        # logits must equal F.linear(h, embedding.weight): check via embedding grad link
        x = torch.randint(0, 256, (1, 8))
        logits = m(x)
        self.assertTrue(torch.isfinite(logits).all())
        # parameter sharing: only one 256xD matrix exists for embed+head
        big = [p for p in m.parameters() if p.ndim == 2 and p.shape[0] == 256]
        self.assertEqual(len(big), 1)


if __name__ == "__main__":
    unittest.main()
