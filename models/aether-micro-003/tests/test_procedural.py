"""Procedural retrieval data tests: determinism, copy property, splits."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import procedural as p  # noqa: E402


class TestWindows(unittest.TestCase):
    def test_length_and_shift(self):
        rng = random.Random(11)
        for _ in range(40):
            w = p.generate_window(rng)
            self.assertEqual(len(w["bytes"]), p.WINDOW_BYTES)
            self.assertTrue(w["spans"])
            for sp in w["spans"]:
                self.assertLessEqual(sp["start"] + sp["length"], p.CONTEXT_LEN)
                # answer bytes are a verbatim copy of the stored value
                self.assertEqual(w["bytes"][sp["start"]:sp["start"] + sp["length"]],
                                 sp["value"])
                self.assertIn(sp["value"], w["bytes"][:sp["start"]])

    def test_answer_position_varies(self):
        rng = random.Random(99)
        starts = []
        for _ in range(100):
            w = p.generate_window(rng)
            starts.extend(sp["start"] for sp in w["spans"])
        self.assertGreaterEqual(len(set(starts)), 10)
        self.assertGreater(max(starts) - min(starts), 10)

    def test_multiple_competing_identifiers_and_episodes_occur(self):
        items = p.generate_eval_items(200, "eval_in_distribution", 7000011)
        self.assertTrue(any(it["n_pairs"] >= 2 for it in items))
        rng = random.Random(5)
        episodes = [p.generate_window(rng)["n_episodes"] for _ in range(200)]
        self.assertIn(2, episodes)
        spans = sum(len(p.generate_window(random.Random(i))["spans"])
                    for i in range(100))
        self.assertGreater(spans, 100)

    def test_bytes_printable_or_newline(self):
        rng = random.Random(3)
        for _ in range(30):
            w = p.generate_window(rng)
            for b in w["bytes"]:
                self.assertTrue(32 <= b <= 126 or b == 10)

    def test_determinism(self):
        a = p.generate_window(random.Random(1234))
        b = p.generate_window(random.Random(1234))
        self.assertEqual(a["bytes"], b["bytes"])


class TestBatchSourceResume(unittest.TestCase):
    def test_resume_reproduces_batches(self):
        src = p.ProceduralBatchSource(seed=7, batch_size=4)
        src.next_batch()
        sd = src.state_dict()
        expected = [src.next_batch() for _ in range(3)]
        src2 = p.ProceduralBatchSource(seed=7, batch_size=4)
        src2.load_state_dict(sd)
        for ex, ey, ew in expected:
            gx, gy, gw = src2.next_batch()
            self.assertTrue(torch.equal(ex, gx))
            self.assertTrue(torch.equal(ey, gy))
            self.assertTrue(torch.equal(ew, gw))


class TestAnswerWeighting(unittest.TestCase):
    def test_answer_targets_are_upweighted(self):
        src = p.ProceduralBatchSource(seed=3, batch_size=8,
                                      answer_loss_weight=6.0)
        x, y, w = src.next_batch()
        self.assertEqual(tuple(w.shape), (8, 128))
        self.assertGreater(float((w > 1.0).sum()), 0)
        self.assertEqual(float(w.min()), 1.0)
        self.assertEqual(float(w.max()), 6.0)


class TestEvalSplits(unittest.TestCase):
    def test_template_sets_disjoint(self):
        train = set(p.TRAIN_TEMPLATE_IDS)
        ood = set(p.EVAL_OOD_TEMPLATE_IDS)
        self.assertTrue(train.isdisjoint(ood))

    def test_distractor_vocabularies_disjoint(self):
        train = set(p.TRAIN_DISTRACTOR_WORDS)
        ev = set(p.EVAL_DISTRACTOR_WORDS)
        ood = set(p.OOD_DISTRACTOR_WORDS)
        self.assertTrue(train.isdisjoint(ev))
        self.assertTrue(train.isdisjoint(ood))
        self.assertTrue(ev.isdisjoint(ood))

    def test_eval_items_use_expected_templates(self):
        id_items = p.generate_eval_items(400, "eval_in_distribution", 7000001)
        ood_items = p.generate_eval_items(400, "eval_heldout_template", 7000002)
        self.assertEqual({it["template"] for it in id_items},
                         set(p.TRAIN_TEMPLATE_IDS))
        self.assertEqual({it["template"] for it in ood_items},
                         set(p.EVAL_OOD_TEMPLATE_IDS))
        for it in id_items + ood_items:
            self.assertLessEqual(len(it["full_bytes"]), p.CONTEXT_LEN)
            self.assertEqual(it["prompt"], it["full_bytes"][:it["answer_start"]])
            self.assertEqual(it["answer"],
                             it["full_bytes"][it["answer_start"]:])

    def test_counterfactual_pairs_change_answer(self):
        items = p.generate_eval_items(60, "counterfactual", 7000003)
        for it in items:
            cf = it["counterfactual"]
            self.assertNotEqual(it["answer"], cf["answer"])
            self.assertEqual(it["value"], it["answer"])
            self.assertEqual(cf["value"], cf["answer"])
            # same structure, but the stored value (and hence the prefix and
            # answer) changed
            self.assertEqual(it["template"], cf["template"])
            self.assertEqual(it["key"], cf["key"])
            self.assertEqual(it["n_pairs"], cf["n_pairs"])
            self.assertEqual(it["answer_start"], cf["answer_start"])
            self.assertEqual(len(it["prompt"]), len(cf["prompt"]))
            self.assertNotEqual(it["prompt"], cf["prompt"])

    def test_train_and_eval_content_disjoint(self):
        train_prompts = set()
        rng = random.Random(1_500_000)
        for _ in range(200):
            w = p.generate_window(rng)
            for sp in w["spans"]:
                train_prompts.add(w["bytes"][:sp["start"]])
        eval_prompts = {it["prompt"] for it in
                        p.generate_eval_items(200, "eval_in_distribution", 7_000_001)}
        self.assertEqual(train_prompts & eval_prompts, set())


if __name__ == "__main__":
    unittest.main()
