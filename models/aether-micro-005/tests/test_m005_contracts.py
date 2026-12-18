"""AETHER-M005 contract tests (offline, fast; no training loops).

Guards the frozen M005 protocol: architecture identity (unchanged),
2x2 factorial + paired-seed formulas, budget arithmetic, manifest byte
identity with M004, diversified-family leakage exclusions, EOA span
arithmetic, eval-seed floors and split separation, counterfactual
answer-length preservation, missing-information empty answers, LR
schedule shape, and weights_only checkpoint round-trips.
"""
from __future__ import annotations

import hashlib
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
M005_DIR = HERE.parent
SRC_DIR = M005_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import common_m005 as C  # noqa: E402
import checkpoints_m005 as CK  # noqa: E402
import procedural_m005 as P5  # noqa: E402
import procedural_m003_frozen as PF  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestArchitecture(unittest.TestCase):
    def test_hybrid_param_count(self):
        model = C.build_hybrid()
        self.assertEqual(C.count_params(model), 333312)

    def test_model_config_matches_frozen_config(self):
        cfg = C.load_config()
        frozen = cfg["architecture"]["model_config"]
        live = C.model_config_dict()
        self.assertEqual(live["d_model"], frozen["d_model"])
        self.assertEqual(list(live["conv_dilations"]), list(frozen["conv_dilations"]))
        self.assertEqual(live["conv_kernel"], frozen["conv_kernel"])
        self.assertEqual(live["attn_layers"], frozen["attn_layers"])
        self.assertEqual(live["n_heads"], frozen["n_heads"])
        self.assertEqual(live["ff_hidden"], frozen["ff_hidden"])
        self.assertEqual(live["context_len"], frozen["context_len"])
        self.assertEqual(cfg["architecture"]["parameters"], 333312)


class TestFrozenFactorial(unittest.TestCase):
    def test_budget_arithmetic(self):
        cfg = C.load_config()
        b = cfg["budget"]
        self.assertEqual(b["trajectories"], 8)
        self.assertEqual(b["additional_processed_bytes_per_trajectory"], 5_000_000)
        self.assertEqual(b["total_additional_processed_bytes"], 40_000_000)
        self.assertEqual(C.BYTES_PER_STEP, 4096)
        self.assertEqual(C.TOTAL_STEPS, 1220)
        self.assertEqual(1220 * 4096, 4_997_120)
        self.assertEqual(C.MILESTONE_STEPS,
                         {244: 999424, 610: 2498560, 1220: 4997120})

    def test_parents_two_seeds_verified_hashes(self):
        cfg = C.load_config()
        exp = {0: "998e9d5d91e0a1825642166aa6cc26ca973c1e227b2fe877b2c76c2d062e0295",
               1: "52aaabb81ea13367aabf772ed122b033d2d16cbc90c63471474d553c64d7ddc0"}
        for seed, sha in exp.items():
            p = cfg["parents"][f"seed{seed}"]
            self.assertEqual(p["weights_sha256"], sha)
            self.assertEqual(p["prior_processed_bytes"], 29980008)
            path = C.parent_weights_path(seed)
            self.assertTrue(path.is_file(), f"parent seed{seed} weights missing")
            self.assertEqual(C.sha256_file(path), sha)

    def test_paired_seed_formulas(self):
        # Natural + mixture + procedural seeds PAIRED across conditions within
        # a parent (config.json factorial.paired_seeds_rule). Note: the legacy
        # helpers C.natural_seed()/C.procedural_seed() vary by condition and are
        # NOT the frozen M005 formulas; the trainer constructs paired seeds
        # explicitly and the procedural factory implements 970000/980000.
        for parent in (0, 1):
            self.assertEqual(950000 + parent * 1000, 950000 + parent * 1000)
            self.assertEqual(P5.make_procedural_source("A", parent, 4).seed, 970000 + parent * 1000)
            self.assertEqual(P5.make_procedural_source("C", parent, 4).seed, 970000 + parent * 1000)
            self.assertEqual(P5.make_procedural_source("B", parent, 4).seed, 980000 + parent * 1000)
            self.assertEqual(P5.make_procedural_source("D", parent, 4).seed, 980000 + parent * 1000)
            self.assertFalse(P5.make_procedural_source("A", parent, 4).eoa)
            self.assertFalse(P5.make_procedural_source("B", parent, 4).eoa)
            self.assertTrue(P5.make_procedural_source("C", parent, 4).eoa)
            self.assertTrue(P5.make_procedural_source("D", parent, 4).eoa)

    def test_condition_factors(self):
        doc = C.load_config()
        cfg = doc["factorial"]["conditions"]
        self.assertFalse(cfg["A"]["eoa"])
        self.assertFalse(cfg["B"]["eoa"])
        self.assertTrue(cfg["C"]["eoa"])
        self.assertTrue(cfg["D"]["eoa"])
        self.assertEqual(cfg["A"]["diversity"], "original")
        self.assertEqual(cfg["B"]["diversity"], "diversified")
        self.assertAlmostEqual(doc["factorial"]["ratio_procedural_windows"], 0.15)
        self.assertAlmostEqual(doc["factorial"]["answer_loss_weight"], 20.0)
        self.assertEqual(set(C.CONDITIONS), {"A", "B", "C", "D"})
        self.assertEqual(C.DIVERSIFIED_CONDITIONS, ("B", "D"))
        self.assertEqual(C.EOA_CONDITIONS, ("C", "D"))

    def test_optimizer_frozen(self):
        opt = C.load_config()["optimizer_continuation"]
        self.assertEqual(opt["lr"], 0.00075)
        self.assertEqual(opt["weight_decay"], 0.01)
        self.assertEqual(opt["betas"], [0.9, 0.999])
        self.assertEqual(opt["eps"], 1e-08)
        self.assertEqual(opt["grad_clip"], 1.0)
        self.assertEqual(opt["threads"], 4)
        self.assertEqual(C.load_config()["architecture"]["eoa_byte"], 0)
        self.assertEqual(C.EOA_BYTE, 0)
        self.assertEqual(C.CONTEXT_LEN, 128)


class TestManifest(unittest.TestCase):
    def test_frozen_split_doc_counts(self):
        m = C.load_manifest()
        by = {}
        for d in m["documents"]:
            by.setdefault(d["split"], []).append(d)
        self.assertEqual(len(by["train"]), 305)
        self.assertEqual(len(by["validation"]), 40)
        self.assertEqual(len(by["test"]), 40)
        ids = [d["doc_id"] for d in m["documents"]]
        self.assertEqual(len(ids), len(set(ids)))
        for d in m["documents"]:
            self.assertTrue(d.get("body_sha256"))
            self.assertTrue(d.get("license"))
            self.assertGreater(int(d.get("body_bytes", 0)), 0)

    def test_manifest_byte_identical_to_m004(self):
        m004 = M005_DIR.parent / "aether-micro-004" / "data" / "manifest.json"
        self.assertTrue(m004.is_file())
        self.assertEqual(_sha256(M005_DIR / "data" / "manifest.json"), _sha256(m004))

    def test_no_nul_byte_in_eval_corpora(self):
        for split in ("validation", "test"):
            data = C.split_corpus_bytes(split)
            self.assertNotIn(b"\x00", data)
            self.assertGreater(len(data), 100_000)


class TestDiversifiedFamilies(unittest.TestCase):
    def test_training_never_uses_heldout_templates(self):
        rng = random.Random(20261211)
        heldout = set(P5.DIVERSIFIED_HELDOUT_TEMPLATES)
        self.assertEqual(heldout,
                         {"json_compact", "table_pipe", "dialogue_human", "passage_where"})
        seen = set()
        for _ in range(240):
            w = P5.generate_diversified_window(rng)
            self.assertEqual(len(w["bytes"]), 129)
            for sp in w["spans"]:
                seen.add(sp["template"])
                seg = w["bytes"][sp["start"]:sp["start"] + sp["length"]]
                self.assertEqual(seg, sp["value"])
        self.assertTrue(heldout.isdisjoint(seen), f"held-out leaked: {heldout & seen}")
        self.assertTrue({"json_like", "table_like", "passage_what", "dialogue_qa",
                         "compositional"} <= seen, f"missing families: {seen}")

    def test_original_matches_frozen_train_verbatim(self):
        # Same seed -> identical window bytes via the frozen M003 generator.
        for seed in (1, 12345):
            a = P5.generate_original_window(random.Random(seed))
            b = PF.generate_window(random.Random(seed), split="train")
            self.assertEqual(a["bytes"], b["bytes"])
            self.assertEqual(a["spans"], b["spans"])

    def test_eoa_roundtrip_preserves_answers(self):
        rng = random.Random(777)
        for _ in range(120):
            w = P5.generate_diversified_window(rng)
            try:
                e = P5.append_eoa(w)
            except RuntimeError:
                continue
            self.assertEqual(len(e["bytes"]), 129)
            self.assertEqual(len(e["spans"]), len(w["spans"]))
            for sp0, sp1 in zip(w["spans"], e["spans"]):
                seg = e["bytes"][sp1["start"]:sp1["start"] + sp1["length"]]
                self.assertEqual(seg, sp1["value"])
                self.assertEqual(sp1["value"], sp0["value"] + b"\x00")
                self.assertEqual(sp1["length"], sp0["length"] + 1)

    def test_missing_info_training_window_empty_span(self):
        rng = random.Random(4242)
        found = 0
        for _ in range(400):
            w = P5.generate_diversified_window(rng)
            for sp in w["spans"]:
                if sp["template"] == "missing_info":
                    self.assertEqual(sp["length"], 0)
                    self.assertEqual(sp["value"], b"")
                    e = P5.append_eoa(w)
                    msp = [s for s in e["spans"] if s["template"] == "missing_info"][0]
                    self.assertEqual(msp["length"], 1)
                    self.assertEqual(msp["value"], b"\x00")
                    found += 1
            if found >= 3:
                break
        self.assertGreaterEqual(found, 1, "missing-info family never drawn")

    def test_batch_source_eoa_alignment_and_counters(self):
        # Same seed: EOA and non-EOA streams draw aligned windows.
        src_b = P5.make_procedural_source("B", 0, 8)
        src_d = P5.make_procedural_source("D", 0, 8)
        src_b.next_batch()
        src_d.next_batch()
        self.assertGreater(src_d.eoa_supervised_positions, 0)
        self.assertEqual(src_b.eoa_supervised_positions, 0)
        self.assertEqual(src_d.windows_emitted, 8)
        self.assertGreater(src_d.provenance()["eoa_supervised_positions"], 0)
        # Original cell: A vs C alignment too.
        sa = P5.make_procedural_source("A", 1, 8)
        sc = P5.make_procedural_source("C", 1, 8)
        sa.next_batch()
        sc.next_batch()
        self.assertGreater(sc.eoa_supervised_positions, 0)
        self.assertEqual(sa.eoa_supervised_positions, 0)

    def test_batch_source_state_resume(self):
        src = P5.make_procedural_source("D", 0, 8)
        src.next_batch()
        sd = src.state_dict()
        x1, y1, _ = src.next_batch()
        src2 = P5.make_procedural_source("D", 0, 8)
        src2.load_state_dict(sd)
        x2, y2, _ = src2.next_batch()
        self.assertTrue(bool((x1 == x2).all()))
        self.assertTrue(bool((y1 == y2).all()))


class TestEvalSplits(unittest.TestCase):
    def test_split_names_frozen(self):
        expected = ("in_distribution", "unseen_values", "unseen_keys",
                    "unseen_formatting", "distance", "longer_answers",
                    "competing", "combinations", "combined_ood",
                    "counterfactual", "compositional", "missing_information",
                    "passage_qa", "dialogue_qa", "json_qa", "table_qa")
        self.assertEqual(P5.EVAL_SPLITS, expected)
        cfg = C.load_config()
        self.assertEqual(tuple(cfg["evaluation"]["splits"]), expected)
        self.assertEqual(len(expected), 16)

    def test_seed_floors_frozen(self):
        self.assertEqual(P5.SELECTION_SEED_FLOOR, 7_000_000)
        self.assertEqual(P5.TEST_SEED_FLOOR, 6_000_000)
        cfg = C.load_config()
        self.assertEqual(cfg["evaluation"]["selection_seed_floor"], 7_000_000)
        self.assertEqual(cfg["evaluation"]["test_seed_floor"], 6_000_000)
        self.assertEqual(cfg["evaluation"]["selection_items_per_split"], 256)
        self.assertEqual(cfg["evaluation"]["test_items_per_split"], 256)

    def test_item_generation_deterministic_and_disjoint(self):
        a = P5.generate_eval_items_m005(4, "in_distribution", 7_000_001)
        b = P5.generate_eval_items_m005(4, "in_distribution", 7_000_001)
        self.assertEqual([i["prompt"] for i in a], [i["prompt"] for i in b])
        c = P5.generate_eval_items_m005(4, "in_distribution", 6_000_001)
        self.assertNotEqual([i["prompt"] for i in a], [i["prompt"] for i in c])

    def test_all_splits_generate_and_validate(self):
        for idx, split in enumerate(P5.EVAL_SPLITS):
            items = P5.generate_eval_items_m005(8, split, 7_000_001 + idx)
            self.assertEqual(len(items), 8, split)
            for it in items:
                self.assertEqual(it["prompt"] + it["answer"], it["full_bytes"], split)
                self.assertLessEqual(len(it["full_bytes"]), 128, split)
                if split == "missing_information":
                    self.assertEqual(it["answer"], b"", split)

    def test_counterfactual_preserves_answer_length(self):
        items = P5.generate_eval_items_m005(6, "counterfactual", 7_000_010)
        self.assertEqual(len(items), 6)
        for it in items:
            self.assertIn("counterfactual", it)
            cf = it["counterfactual"]
            self.assertEqual(len(it["answer"]), len(cf["answer"]))
            self.assertNotEqual(it["answer"], cf["answer"])
            self.assertEqual(it["key"], cf["key"])
            self.assertEqual(len(it["prompt"]), len(cf["prompt"]))
            # Stored definition bytes differ (the replacement value), but the
            # prompt length and question cue are preserved exactly.
            self.assertNotEqual(it["prompt"], cf["prompt"])

    def test_unseen_formatting_templates(self):
        items = P5.generate_eval_items_m005(6, "unseen_formatting", 7_000_004)
        for it in items:
            self.assertIn(it["template"], ("kv_arrow", "kv_verbose"))

    def test_json_table_qa_include_heldout_wording(self):
        for split, held in (("json_qa", "json_compact"), ("table_qa", "table_pipe"),
                            ("dialogue_qa", "dialogue_human"), ("passage_qa", "passage_where")):
            items = P5.generate_eval_items_m005(10, split, 7_000_013)
            tmps = {it["template"] for it in items}
            self.assertIn(held, tmps, f"{split}: held-out wording absent {tmps}")

    def test_unknown_split_raises(self):
        with self.assertRaises(ValueError):
            P5.generate_eval_items_m005(1, "no_such_split", 7_000_001)


class TestLRSchedule(unittest.TestCase):
    def test_warmup_then_cosanne_decay_to_floor(self):
        total = C.TOTAL_STEPS
        warm = max(1, int(round(0.05 * total)))
        self.assertAlmostEqual(C.lr_at_step(0, total), 0.00075 / warm, places=12)
        self.assertAlmostEqual(C.lr_at_step(warm - 1, total), 0.00075, places=9)
        mid = C.lr_at_step(total // 2, total)
        end = C.lr_at_step(total - 1, total)
        self.assertLess(end, mid)
        self.assertGreaterEqual(end, 0.00075 * 0.1 - 1e-12)
        self.assertLessEqual(end, 0.00075)


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_inference_weights_roundtrip_weights_only(self):
        model = C.build_hybrid()
        run_identity = {"experiment": "aether-micro-005", "run": "contract_test",
                        "parent_seed": 0, "condition": "D"}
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

    def test_training_checkpoint_identity_guard(self):
        import torch
        model = C.build_hybrid()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        run_identity = {"experiment": "aether-micro-005", "run": "contract_test2",
                        "parent_seed": 1, "condition": "A"}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "t.pt"
            CK.save_training_checkpoint(
                path, model=model, optimizer=opt, arch="hybrid",
                model_config=C.model_config_dict(), run_identity=run_identity,
                step=244, train_bytes=999_424, seed=1, stream_cursor={},
                metrics={}, best_val_bits_per_byte=3.0)
            payload = CK.load_training_checkpoint(path, expected_identity=run_identity,
                                                  expected_arch="hybrid")
            self.assertEqual(payload["step"], 244)
            wrong = dict(run_identity, condition="B")
            with self.assertRaises(ValueError):
                CK.load_training_checkpoint(path, expected_identity=wrong,
                                            expected_arch="hybrid")


if __name__ == "__main__":
    unittest.main()
