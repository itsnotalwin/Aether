"""Architecture tests: budgets, matching, shapes, causality, receptive field."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from models import (  # noqa: E402
    build_model,
    count_parameters,
    theoretical_receptive_field,
)

M002_DIR = Path(__file__).resolve().parent.parent

PRIMARY = {
    "micro2": {"d_model": 128, "dilations": [1, 2, 4, 8, 16, 32], "conv_kernel": 3},
    "conv_pm": {"d_model": 128, "dilations": [1, 2, 4, 8, 16, 32], "conv_kernel": 3},
    "gru_pm": {"d_model": 197, "n_layers": 1},
    "transformer_pm": {"d_model": 144, "n_layers": 2, "n_heads": 4, "ff_hidden": 192, "context_len": 128},
}
HISTORICAL = {
    "micro1": {"d_model": 128, "conv_kernel": 9},
    "gru1": {"d_model": 128, "n_layers": 2},
}
EXPECTED = {
    "micro2": 334848, "conv_pm": 336384, "gru_pm": 335156,
    "transformer_pm": 335040, "micro1": 150400, "gru1": 263936,
}


class TestParameterCounts(unittest.TestCase):
    def test_exact_counts(self):
        for arch, cfg in {**PRIMARY, **HISTORICAL}.items():
            with self.subTest(arch=arch):
                self.assertEqual(count_parameters(build_model(arch, cfg)), EXPECTED[arch])

    def test_primary_matching_within_5_percent(self):
        target = EXPECTED["micro2"]
        for arch in PRIMARY:
            with self.subTest(arch=arch):
                frac = abs(EXPECTED[arch] - target) / target
                self.assertLessEqual(frac, 0.05, f"{arch} off by {frac:.3%}")

    def test_all_within_150k_500k(self):
        for arch, cfg in {**PRIMARY, **HISTORICAL}.items():
            with self.subTest(arch=arch):
                n = count_parameters(build_model(arch, cfg))
                self.assertGreaterEqual(n, 150_000)
                self.assertLessEqual(n, 500_000)


class TestShapesAndCausality(unittest.TestCase):
    def test_output_shape(self):
        for arch, cfg in {**PRIMARY, **HISTORICAL}.items():
            with self.subTest(arch=arch):
                m = build_model(arch, cfg).eval()
                x = torch.randint(0, 256, (2, 37))
                with torch.no_grad():
                    y = m(x)
                self.assertEqual(tuple(y.shape), (2, 37, 256))

    def test_causal_future_invariance(self):
        torch.manual_seed(0)
        for arch, cfg in {**PRIMARY, **HISTORICAL}.items():
            with self.subTest(arch=arch):
                m = build_model(arch, cfg).eval()
                x = torch.randint(0, 256, (1, 64))
                x2 = x.clone()
                x2[0, 40:] = (x2[0, 40:] + 1) % 256
                with torch.no_grad():
                    leak = (m(x) - m(x2))[:, :40].abs().max().item()
                self.assertEqual(leak, 0.0, f"{arch} leaks future info: {leak}")

    def test_micro2_receptive_field_and_connectivity(self):
        m = build_model("micro2", PRIMARY["micro2"]).eval()
        self.assertEqual(m.receptive_field, 127)
        self.assertEqual(theoretical_receptive_field(m), 127)
        # Connectivity: perturbing byte 0 must fan out through the dilation
        # stack to position 126 after block 5 (dil=32). At init the influence
        # on the final logits is below float32 resolution, so assert exact
        # activation-level reach: after each block the perturbed frontier is
        # 2*(1+2+...+dil)-... i.e. 3,7,15,31,63,127 positions wide.
        torch.manual_seed(1)
        x = torch.randint(0, 256, (1, 128))
        x2 = x.clone()
        x2[0, 0] = (x2[0, 0] + 1) % 256
        expected_frontier = [3, 7, 15, 31, 63, 127]
        with torch.no_grad():
            a, b = m.embedding(x), m.embedding(x2)
            for blk, want in zip(m.blocks, expected_frontier):
                a, b = blk(a), blk(b)
                changed = torch.nonzero((a - b).abs().amax(dim=-1)[0] > 0).numel()
                self.assertEqual(int(changed), want,
                                 f"frontier {changed} != expected {want}")

    def test_micro1_receptive_field_9(self):
        m = build_model("micro1", HISTORICAL["micro1"]).eval()
        self.assertEqual(theoretical_receptive_field(m), 9)
        # Perturbing byte 0 of a 128 window cannot affect position >= 9 outputs.
        torch.manual_seed(2)
        x = torch.randint(0, 256, (1, 128))
        x2 = x.clone()
        x2[0, 0] = (x2[0, 0] + 1) % 256
        with torch.no_grad():
            d_after = (m(x) - m(x2))[0, 9:].abs().max().item()
            d_at8 = (m(x) - m(x2))[0, 8].abs().max().item()
        self.assertEqual(d_after, 0.0)
        self.assertGreater(d_at8, 0.0)


if __name__ == "__main__":
    unittest.main()
