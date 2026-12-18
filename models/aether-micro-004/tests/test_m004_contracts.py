"""AETHER-M004 contract tests (offline, fast; no training loops).

Guards the frozen protocol: architecture identity, config/manifest split
totals, EOA byte absence in natural corpora, curriculum stage boundaries,
EOA span arithmetic, eval-seed floors and split separation, counterfactual
length preservation, milestone byte accounting, LR schedule shape, and
weights_only checkpoint round-trips (incl. the packaged inference CLI).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
M004_DIR = HERE.parent
SRC_DIR = M004_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(M004_DIR / "package"))
sys.path.insert(0, str(M004_DIR / "scripts"))

import common_m004 as C  # noqa: E402
import checkpoints_m004 as CK  # noqa: E402
import procedural_m004 as P4  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestArchitecture(unittest.TestCase):
    def test_hybrid_param_count(self):
        model = C.build_hybrid()
        self.assertEqual(C.count_params(model), 333312)

    def test_model_config_matches_frozen_config(self):
        cfg = C.load_config()
        frozen = cfg["architectures"]["hybrid"]["model_config"]
        live = C.model_config_dict()
        self.assertEqual(live["d_model"], frozen["d_model"])
        self.assertEqual(list(live["conv_dilations"]), list(frozen["conv_dilations"]))
        self.assertEqual(live["conv_kernel"], frozen["conv_kernel"])
        self.assertEqual(live["attn_layers"], frozen["attn_layers"])
        self.assertEqual(live["n_heads"], frozen["n_heads"])
        self.assertEqual(live["ff_hidden"], frozen["ff_hidden"])
        self.assertEqual(live["context_len"], frozen["context_len"])
        self.assertEqual(cfg["architectures"]["hybrid"]["parameters"], 333312)

    def test_models_py_byte_identical_to_m003(self):
        m004_models = M004_DIR / "src" / "models.py"
        m003_models = M004_DIR.parent / "aether-micro-003" / "src" / "models.py"
        self.assertTrue(m003_models.is_file(), "M003 models.py must exist")
        self.assertEqual(_sha256(m004_models), _sha256(m003_models))

    def test_frozen_procedural_identical_to_m003(self):
        frozen = M004_DIR / "src" / "procedural_m003_frozen.py"
        m003_proc = M004_DIR.parent / "aether-micro-003" / "src" / "procedural.py"
        self.assertTrue(m003_proc.is_file(), "M003 procedural.py must exist")
        self.assertEqual(_sha256(frozen), _sha256(m003_proc))
        self.assertEqual(_sha256(frozen),
                         "0d8a301692b2e8e694d25ec12a8ec11ebc3a9fa15588b596cc141bb294c25b2c")


class TestConfigProtocol(unittest.TestCase):
    def test_budget_arithmetic(self):
        cfg = C.load_config()
        budget = cfg["continuation"]["budget"]
        self.assertEqual(budget["strict_r0_trajectories"], 6)
        self.assertEqual(budget["additional_processed_bytes_per_trajectory"], 20_000_000)
        self.assertEqual(budget["total_additional_processed_bytes"], 120_000_000)
        self.assertEqual(C.BYTES_PER_STEP, 4096)
        self.assertEqual(C.TOTAL_STEPS, 4882)
        self.assertEqual(4882 * 4096, 19_996_672)
        # Trainer labels milestones by step*4096 (see train_continue_m004.py):
        # final summary continued_bytes = 4882*4096 = 19_996_672 (verified
        # against cont_A_seed0 summary.json). Assert the milestone labels:
        self.assertEqual(C.MILESTONE_STEPS,
                         {244: 1_000_000, 1220: 5_000_000, 2441: 10_000_000, 4882: 20_000_000})
        self.assertEqual(1220 * 4096, 4_997_120)
        self.assertEqual(2441 * 4096, 9_998_336)

    def test_parents_two_seeds_final_budget(self):
        cfg = C.load_config()
        parents = cfg["continuation"]["parents"]
        self.assertEqual([p["seed"] for p in parents], [0, 1])
        for p in parents:
            self.assertIn("milestone_9998336.weights.pt", p["checkpoint"])
            self.assertEqual(len(p["checkpoint_sha256"]), 64)
        self.assertEqual(cfg["continuation"]["prior_processed_bytes"], 9_998_336)

    def test_conditions_and_optimizer_frozen(self):
        cfg = C.load_config()
        conds = cfg["continuation"]["conditions"]
        self.assertEqual(set(conds), {"A_natural", "B_mixed_frozen", "C_curriculum"})
        opt = cfg["continuation"]["optimizer_continuation"]
        self.assertEqual(opt["lr"], 0.0015)
        self.assertEqual(opt["weight_decay"], 0.01)
        self.assertEqual(cfg["continuation"]["grad_clip"], 1.0)
        self.assertEqual(cfg["procedural_m003_frozen"]["ratio"], 0.15)
        self.assertEqual(cfg["procedural_m003_frozen"]["answer_loss_weight"], 20.0)
        self.assertEqual(cfg["procedural_m004"]["ratio"], 0.15)
        self.assertEqual(cfg["procedural_m004"]["answer_loss_weight"], 20.0)
        self.assertEqual(C.RATIO, 0.15)
        self.assertEqual(C.ANSWER_WEIGHT, 20.0)

    def test_eoa_byte_frozen(self):
        cfg = C.load_config()
        self.assertEqual(cfg["eoa"]["byte"], 0)
        self.assertEqual(C.EOA_BYTE, 0)
        self.assertEqual(cfg["context_len"], 128)
        self.assertEqual(C.CONTEXT_LEN, 128)


class TestManifest(unittest.TestCase):
    def test_frozen_split_totals(self):
        cfg = C.load_config()
        totals = cfg["data"]["manifest_totals_verified"]
        self.assertEqual(totals["train_docs"], 305)
        self.assertEqual(totals["validation_docs"], 40)
        self.assertEqual(totals["test_docs"], 40)

        manifest = C.load_manifest()
        docs = manifest["documents"]
        by_split = {}
        for d in docs:
            by_split.setdefault(d["split"], []).append(d)
        self.assertEqual(len(by_split["train"]), totals["train_docs"])
        self.assertEqual(len(by_split["validation"]), totals["validation_docs"])
        self.assertEqual(len(by_split["test"]), totals["test_docs"])
        train_bytes = sum(int(d["body_bytes"]) for d in by_split["train"])
        val_bytes = sum(int(d["body_bytes"]) for d in by_split["validation"])
        test_bytes = sum(int(d["body_bytes"]) for d in by_split["test"])
        self.assertEqual(train_bytes, totals["train_body_bytes"])
        self.assertEqual(val_bytes, totals["validation_body_bytes"])
        self.assertEqual(test_bytes, totals["test_body_bytes"])

    def test_disjoint_doc_ids_and_licenses(self):
        manifest = C.load_manifest()
        ids = [d["doc_id"] for d in manifest["documents"]]
        self.assertEqual(len(ids), len(set(ids)))
        for d in manifest["documents"]:
            self.assertIn(d["split"], ("train", "validation", "test"))
            self.assertTrue(d.get("body_sha256"))
            self.assertTrue(d.get("license"))
            self.assertGreater(int(d.get("body_bytes", 0)), 0)

    def test_no_nul_byte_in_eval_corpora(self):
        for split in ("validation", "test"):
            data = C.split_corpus_bytes(split)
            self.assertNotIn(b"\x00", data)
            self.assertGreater(len(data), 100_000)


class TestCurriculum(unittest.TestCase):
    def test_stage_boundaries(self):
        self.assertEqual(P4.curriculum_stage(0.0), 1)
        self.assertEqual(P4.curriculum_stage(0.099), 1)
        self.assertEqual(P4.curriculum_stage(0.10), 2)
        self.assertEqual(P4.curriculum_stage(0.299), 2)
        self.assertEqual(P4.curriculum_stage(0.30), 3)
        self.assertEqual(P4.curriculum_stage(0.599), 3)
        self.assertEqual(P4.curriculum_stage(0.60), 4)
        self.assertEqual(P4.curriculum_stage(0.849), 4)
        self.assertEqual(P4.curriculum_stage(0.85), 5)
        self.assertEqual(P4.curriculum_stage(1.0), 5)

    def test_stage1_copying_only(self):
        cfg = P4.stage_config(1)
        self.assertEqual(cfg["templates"], ["copy_numbered"])
        self.assertEqual(cfg["pairs"], (1, 1))

    def test_stage5_many_pairs(self):
        cfg = P4.stage_config(5)
        self.assertEqual(cfg["pairs"], (1, 3))

    def test_invalid_stage_raises(self):
        with self.assertRaises(ValueError):
            P4.stage_config(6)

    def test_curriculum_window_spans_end_with_eoa(self):
        rng = random.Random(20261209)
        for stage in (1, 2, 3, 4, 5):
            for _ in range(6):
                w = P4.generate_curriculum_window(rng, stage)
                self.assertEqual(len(w["bytes"]), 129)
                self.assertGreaterEqual(len(w["spans"]), 1)
                for sp in w["spans"]:
                    seg = w["bytes"][sp["start"]:sp["start"] + sp["length"]]
                    self.assertEqual(seg, sp["value"])
                    self.assertEqual(seg[-1], P4.EOA_BYTE)


class TestEvalSplits(unittest.TestCase):
    def test_split_names_frozen(self):
        expected = ("in_distribution", "unseen_values", "unseen_keys",
                    "unseen_formatting", "distance", "longer_answers",
                    "competing", "combinations", "combined_ood", "counterfactual")
        self.assertEqual(P4.EVAL_SPLITS, expected)

    def test_seed_floors_frozen(self):
        self.assertEqual(P4.SELECTION_SEED_FLOOR, 9_000_000)
        self.assertEqual(P4.TEST_SEED_FLOOR, 8_000_000)
        cfg = C.load_config()
        self.assertEqual(cfg["evaluation"]["selection_seeds"]["all_splits"], 9_000_001)
        self.assertEqual(cfg["evaluation"]["test_seeds"]["all_splits"], 8_000_001)
        self.assertEqual(cfg["evaluation"]["selection_items"], 128)
        self.assertEqual(cfg["evaluation"]["test_items"], 256)

    def test_item_generation_deterministic_and_disjoint(self):
        a = P4.generate_eval_items_m004(4, "in_distribution", 9_000_001)
        b = P4.generate_eval_items_m004(4, "in_distribution", 9_000_001)
        self.assertEqual([i["prompt"] for i in a], [i["prompt"] for i in b])
        c = P4.generate_eval_items_m004(4, "in_distribution", 8_000_001)
        self.assertNotEqual([i["prompt"] for i in a], [i["prompt"] for i in c])

    def test_unseen_formatting_uses_heldout_templates(self):
        items = P4.generate_eval_items_m004(6, "unseen_formatting", 9_000_004)
        for it in items:
            self.assertIn(it["template"], ("kv_arrow", "kv_verbose"))

    def test_counterfactual_preserves_answer_length(self):
        items = P4.generate_eval_items_m004(6, "counterfactual", 9_000_010)
        self.assertEqual(len(items), 6)
        for it in items:
            self.assertIn("counterfactual", it)
            cf = it["counterfactual"]
            self.assertEqual(len(it["answer"]), len(cf["answer"]))
            self.assertNotEqual(it["answer"], cf["answer"])
            self.assertEqual(it["key"], cf["key"])

    def test_unknown_split_raises(self):
        with self.assertRaises(ValueError):
            P4.generate_eval_items_m004(1, "no_such_split", 9_000_001)


class TestLRSchedule(unittest.TestCase):
    def test_warmup_then_cosanne_decay_to_floor(self):
        total = C.TOTAL_STEPS
        warm = max(1, int(round(0.05 * total)))
        self.assertAlmostEqual(C.lr_at_step(0, total), 0.0015 / warm, places=12)
        self.assertAlmostEqual(C.lr_at_step(warm - 1, total), 0.0015, places=9)
        mid = C.lr_at_step(total // 2, total)
        end = C.lr_at_step(total - 1, total)
        self.assertLess(end, mid)
        self.assertGreaterEqual(end, 0.0015 * 0.1 - 1e-12)
        self.assertLessEqual(end, 0.0015)


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_inference_weights_roundtrip_weights_only(self):
        model = C.build_hybrid()
        run_identity = {"experiment": "aether-micro-004", "run": "contract_test",
                        "parent_seed": 0, "condition": "A"}
        metadata = {"continued_bytes": 4_997_120, "step": 1220}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.weights.pt"
            CK.save_inference_weights(path, model=model, arch="hybrid",
                                      model_config=C.model_config_dict(),
                                      run_identity=run_identity, metadata=metadata)
            payload = CK.load_inference_weights(path)
            self.assertEqual(payload["format"], CK.INFERENCE_FORMAT)
            self.assertEqual(payload["metadata"]["continued_bytes"], 4_997_120)
            fresh = C.build_hybrid()
            fresh.load_state_dict(payload["state_dict"], strict=True)
            self.assertEqual(C.count_params(fresh), 333312)

    def test_packaged_cli_loads_weights(self):
        import aether_infer  # package/aether_infer.py (sys.path above)
        model = C.build_hybrid()
        run_identity = {"experiment": "aether-micro-004", "run": "contract_test_cli",
                        "parent_seed": 1, "condition": "C"}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "aether-m004.weights.pt"
            CK.save_inference_weights(path, model=model, arch="hybrid",
                                      model_config=C.model_config_dict(),
                                      run_identity=run_identity,
                                      metadata={"continued_bytes": 19_996_672})
            loaded, payload = aether_infer.load_weights(path)
            self.assertEqual(C.count_params(loaded), 333312)
            out, _terminated = aether_infer.greedy_bytes(
                loaded, b"K:falcon7x V:harbor; Q:falcon7x A:", 4, stop_at_eoa=False)
            self.assertEqual(len(out), 4)


if __name__ == "__main__":
    unittest.main()
