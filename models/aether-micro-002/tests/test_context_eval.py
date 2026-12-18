"""Context-evaluation plumbing tests (structure, not learned quality)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from context_eval import (  # noqa: E402
    CONTEXT_LIMITS,
    _make_copy_fixture,
    context_sweep,
    copy_probe,
)
from models import build_model  # noqa: E402
from stream_data import fixture_documents  # noqa: E402


class TestContextEval(unittest.TestCase):
    def test_limits_are_the_frozen_set(self):
        self.assertEqual(CONTEXT_LIMITS, (9, 16, 32, 64, 128))

    def test_copy_fixture_structure(self):
        items = _make_copy_fixture(n_items=4, seed=1)
        for it in items:
            text, code = it["text"], it["code"]
            self.assertTrue(text.endswith(code + b"\n"))
            self.assertIn(b"CODE:" + code, text)
            self.assertTrue(all(0 <= p < len(text) for p in it["copy_positions"]))

    def test_copy_probe_runs_on_tiny_model(self):
        torch.manual_seed(0)
        m = build_model("micro1", {"d_model": 32}).eval()
        res = copy_probe(m, context_len=128, n_items=4)
        self.assertIn("bits_per_byte", res)
        self.assertGreaterEqual(res["exact_copy_item_rate"], 0.0)
        self.assertLessEqual(res["exact_copy_item_rate"], 1.0)

    def test_context_sweep_same_targets_each_limit(self):
        torch.manual_seed(0)
        m = build_model("micro1", {"d_model": 32}).eval()
        data = fixture_documents(n_docs=1, doc_bytes=60000, seed=9)[0]
        res = context_sweep(m, data, n_targets=64, seed=3)
        ns = {res["limits"][str(L)]["n_targets"] for L in CONTEXT_LIMITS}
        self.assertEqual(len(ns), 1, "target sets differ across context limits")


if __name__ == "__main__":
    unittest.main()
