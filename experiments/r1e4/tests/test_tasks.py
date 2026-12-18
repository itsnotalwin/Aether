from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reference import solve, validate_labels
from shortcuts import shortcut_audit
from tasks import TASKS, generate, get_task, oracle_routes


class TaskReferenceTests(unittest.TestCase):
    def test_every_task_multiple_lengths_and_seeds(self):
        for name in TASKS:
            lengths = (2, 8, 16) if name == "program" else (1, 2, 8, 16)
            for length in lengths:
                for seed in (3, 19):
                    with self.subTest(task=name, length=length, seed=seed):
                        x, y = generate(name, 48, length, torch.Generator().manual_seed(seed), split="eval")
                        report = validate_labels(name, x, y)
                        self.assertTrue(report["exact"], report)
                        self.assertEqual(x.dtype, torch.int64)
                        self.assertEqual(y.dtype, torch.int64)
                        self.assertTrue(bool(((y >= 0) & (y < get_task(name).num_classes)).all()))

    def test_deterministic_generator(self):
        a = generate("registers2", 12, 9, torch.Generator().manual_seed(88))
        b = generate("registers2", 12, 9, torch.Generator().manual_seed(88))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_noncommutative_s3_witness(self):
        # r=(1,2,0), s=(0,2,1): r(s(0))=1 but s(r(0))=2.
        r, s = (1, 2, 0), (0, 2, 1)
        self.assertNotEqual(r[s[0]], s[r[0]])
        self.assertNotEqual(solve("perm_s3", [1, 3]), solve("perm_s3", [3, 1]))

    def test_program_held_out_combinations(self):
        held = {(8, 10), (9, 12)}
        for split in ("train", "eval"):
            x, _ = generate("program", 100, 8, torch.Generator().manual_seed(11), split=split)
            for row in x:
                pairs = set(zip(row[1:-1].tolist(), row[2:].tolist()))
                if split == "train":
                    self.assertFalse(pairs & held)
                else:
                    self.assertTrue(pairs & held)

    def test_arithmetic_width_and_suffix_are_independent(self):
        for name in ("carry_chain", "add_width"):
            for width in (2, 4, 8, 12, 20):
                x, y = generate(name, 64, width, torch.Generator().manual_seed(width), split="eval")
                self.assertEqual(x.shape, (64, width))
                self.assertTrue(validate_labels(name, x, y)["exact"])
            x, y = generate(name, 64, 8, torch.Generator().manual_seed(91), split="eval", suffix=7)
            self.assertEqual(x.shape, (64, 16))
            self.assertTrue((x[:, 8] == 4).all())
            self.assertTrue(validate_labels(name, x, y)["exact"])

    def test_graph_topologies_sizes_and_no_absorbing_self_loops(self):
        for nodes in (3, 4, 5):
            x, y = generate("graph_walk", 80, 12, torch.Generator().manual_seed(nodes),
                            split="eval", n_nodes=nodes)
            self.assertTrue(validate_labels("graph_walk", x, y, n_nodes=nodes)["exact"])
            self.assertEqual(get_task("graph_walk", n_nodes=nodes).num_classes, nodes)
            edges = x[:, :2*nodes]
            for node in range(nodes):
                self.assertFalse((edges[:, 2*node] == node).any())
                self.assertFalse((edges[:, 2*node+1] == node).any())
            self.assertLess(float(torch.bincount(y, minlength=nodes).max() / len(y)), 0.65)

    def test_graph_train_eval_topology_disjoint(self):
        train = generate("graph_walk", 100, 4, torch.Generator().manual_seed(5), split="train")[0]
        ev = generate("graph_walk", 100, 4, torch.Generator().manual_seed(5), split="eval")[0]
        train_graphs = {tuple(row[:8].tolist()) for row in train}
        eval_graphs = {tuple(row[:8].tolist()) for row in ev}
        self.assertFalse(train_graphs & eval_graphs)

    def test_oracle_routes(self):
        x, _ = generate("routing", 4, 7, torch.Generator().manual_seed(2))
        for row in x:
            routes = oracle_routes("routing", row)
            self.assertEqual(routes[0], -1)
            self.assertEqual(len(routes), len(row))
            self.assertTrue(set(routes[1:]) <= {0, 1, 2})


class ShortcutTests(unittest.TestCase):
    def test_order_independent_statistics_do_not_solve_tasks(self):
        for name in TASKS:
            with self.subTest(task=name):
                report = shortcut_audit(name, n=256, length=8, seed=8123)
                self.assertTrue(report["reference"]["exact"])
                self.assertFalse(report["order_independent_solver_rejection"], report)
                self.assertLess(report["shuffled_reference_label_agreement"], 0.95)
                self.assertLess(report["class_balance"]["max_frequency"], 0.90)

    def test_unseen_width_and_suffix_shortcut_audit(self):
        report = shortcut_audit("add_width", n=256, length=6, eval_length=12, seed=99)
        self.assertTrue(report["reference"]["exact"])
        self.assertEqual(report["eval_length"], 12)
        suffixed = shortcut_audit("carry_chain", n=256, length=8, seed=101, suffix=5)
        self.assertTrue(suffixed["reference"]["exact"])


if __name__ == "__main__":
    unittest.main()
