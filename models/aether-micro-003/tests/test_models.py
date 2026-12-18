"""Architecture tests: exact parameter counts, matching, causality, reach."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from models import (  # noqa: E402
    ARCH_CONFIGS, PRIMARY_ARCHS, approx_macs_per_position, build_model,
    count_parameters, theoretical_context_positions, theoretical_receptive_field,
)

EXPECTED = {"hybrid": 333312, "conv": 336384, "transformer": 335040}
TARGET = 335000


class TestParameters(unittest.TestCase):
    def test_exact_counts(self):
        for arch in PRIMARY_ARCHS:
            with self.subTest(arch=arch):
                self.assertEqual(count_parameters(build_model(arch)), EXPECTED[arch])

    def test_matching_within_5_percent_of_target(self):
        for arch in PRIMARY_ARCHS:
            frac = abs(EXPECTED[arch] - TARGET) / TARGET
            self.assertLessEqual(frac, 0.05, f"{arch} off by {frac:.3%}")

    def test_pairwise_spread_tighter_than_1_percent(self):
        mx, mn = max(EXPECTED.values()), min(EXPECTED.values())
        self.assertLess((mx - mn) / mn, 0.01)


class TestShapesCausalityReach(unittest.TestCase):
    def test_output_shape(self):
        for arch in PRIMARY_ARCHS:
            m = build_model(arch).eval()
            x = torch.randint(0, 256, (2, 37))
            with torch.no_grad():
                y = m(x)
            self.assertEqual(tuple(y.shape), (2, 37, 256))

    def test_causal_future_invariance(self):
        torch.manual_seed(0)
        for arch in PRIMARY_ARCHS:
            with self.subTest(arch=arch):
                m = build_model(arch).eval()
                x = torch.randint(0, 256, (1, 64))
                x2 = x.clone()
                x2[0, 40:] = (x2[0, 40:] + 1) % 256
                with torch.no_grad():
                    leak = (m(x) - m(x2))[:, :40].abs().max().item()
                self.assertEqual(leak, 0.0, f"{arch} leaks future info")

    def test_conv_receptive_field_is_127_not_full_128(self):
        m = build_model("conv")
        self.assertEqual(theoretical_receptive_field(m), 127)
        # 127 positions visible at the final step means the first byte of a
        # 128-byte input window is NOT visible: the M002 report's description
        # ("covers every position") was wrong and is corrected here.
        self.assertEqual(theoretical_context_positions(m), 127)
        self.assertLess(theoretical_context_positions(m), 128)

    def test_attention_models_have_full_context_reach(self):
        for arch in ("hybrid", "transformer"):
            self.assertEqual(theoretical_context_positions(build_model(arch)), 128)

    def test_conv_perturbation_frontier(self):
        torch.manual_seed(1)
        m = build_model("conv").eval()
        x = torch.randint(0, 256, (1, 128))
        x2 = x.clone()
        x2[0, 0] = (x2[0, 0] + 1) % 256
        expected = [3, 7, 15, 31, 63, 127]
        with torch.no_grad():
            a, b = m.embedding(x), m.embedding(x2)
            for blk, want in zip(m.blocks, expected):
                a, b = blk(a), blk(b)
                changed = torch.nonzero((a - b).abs().amax(dim=-1)[0] > 0).numel()
                self.assertEqual(int(changed), want)

    def test_macs_accounting_positive_and_documented(self):
        for arch in PRIMARY_ARCHS:
            macs = approx_macs_per_position(build_model(arch), 128)
            self.assertIsNotNone(macs)
            self.assertGreater(macs, 250_000)


if __name__ == "__main__":
    unittest.main()
