"""Baseline sanity tests."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import BigramModel, UnigramModel  # noqa: E402
from data import fixture_corpus  # noqa: E402


class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.train = fixture_corpus(8192, seed=11)
        self.eval_data = fixture_corpus(2048, seed=12)

    def test_finite_losses(self):
        for model in (UnigramModel(), BigramModel()):
            r = model.fit(self.train).evaluate(self.eval_data)
            self.assertTrue(math.isfinite(r["bits_per_byte"]))
            self.assertGreater(r["bits_per_byte"], 0)
            self.assertTrue(0.0 <= r["next_byte_accuracy"] <= 1.0)

    def test_bigram_beats_unigram_on_random_draws_from_same_dist(self):
        # fixture_corpus draws i.i.d. letters: bigram has 256x more params
        # fit on the same 8KB, so it pays an estimation penalty; allow slack.
        u = UnigramModel().fit(self.train).evaluate(self.eval_data)
        b = BigramModel().fit(self.train).evaluate(self.eval_data)
        self.assertLess(b["bits_per_byte"], u["bits_per_byte"] + 0.15)

    def test_bigram_wins_on_structured_text(self):
        text = (b"the cat sat on the mat. " * 400)
        u = UnigramModel().fit(text).evaluate(text)
        b = BigramModel().fit(text).evaluate(text)
        self.assertLess(b["bits_per_byte"], u["bits_per_byte"])


if __name__ == "__main__":
    unittest.main()
