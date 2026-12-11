"""Regression tests for the M002 evaluation defects corrected in M003."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from audit import canonical_sha256, validate_completed_run  # noqa: E402
from context_eval import find_repeat_targets  # noqa: E402
from retrieval_eval import evaluate_items, generate_answer, teacher_forced_metrics  # noqa: E402
from text_quality import assert_portable_text, generation_stats, utf8_report  # noqa: E402

TMP_AUDIT = Path(__file__).resolve().parent.parent / "tests" / "_tmp" / "audit"
_CASE = [0]


class _KeepTmp:
    """Create a workspace temp dir and keep it (sandbox-safe cleanup)."""

    def __enter__(self):
        import shutil
        _CASE[0] += 1
        d = TMP_AUDIT / f"case{_CASE[0]}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    def __exit__(self, *exc):
        return False


class DummyCopyModel(torch.nn.Module):
    """Predicts the previous byte (a stand-in for a learned copy circuit)."""

    def forward(self, ids):
        logits = torch.full((ids.size(0), ids.size(1), 256), -20.0)
        prev = torch.cat([ids[:, :1], ids[:, :-1]], dim=1)
        logits.scatter_(2, prev.unsqueeze(-1), 20.0)
        return logits


class TestUtf8Correction(unittest.TestCase):
    def test_invalid_bytes_are_detected(self):
        rep = utf8_report(b"\xff")
        self.assertFalse(rep["valid"])
        self.assertTrue(rep["invalid"])
        self.assertEqual(rep["valid_prefix_bytes"], 0)

    def test_truncated_multibyte_detected(self):
        self.assertFalse(utf8_report(b"caf\xc3")["valid"])

    def test_valid_multibyte(self):
        rep = utf8_report("café".encode("utf-8"))
        self.assertTrue(rep["valid"])
        self.assertEqual(rep["valid_prefix_bytes"], 5)
        self.assertEqual(rep["replacement_chars"], 0)

    def test_errors_replace_never_counts_as_validity(self):
        data = b"abc\xff"
        replaced = data.decode("utf-8", errors="replace")
        self.assertTrue(replaced)  # naive path "succeeds"
        self.assertFalse(utf8_report(data)["valid"])  # corrected path fails
        self.assertEqual(generation_stats(data)["valid_utf8"], False)

    def test_path_scrubbing(self):
        out = assert_portable_text(r"see C:\Users\Alice\secret\file.txt and /home/bob/x")
        self.assertNotIn("Alice", out)
        self.assertNotIn("bob", out)


class TestRepeatProbeWindowCorrection(unittest.TestCase):
    def test_only_in_window_repeats_are_found(self):
        # Repeated 8-gram at offset 100 and 400: at t=400 the earlier copy is
        # 292 bytes away, outside the 128-byte window, so not a candidate.
        data = bytearray(b"x" * 600)
        gram = b"abcdefgh"
        data[100:108] = gram
        data[400:408] = gram
        found = find_repeat_targets(bytes(data), context_len=128, ngram=8,
                                    n_targets=1000, seed=1)
        self.assertNotIn(408, found["positions"])

    def test_in_window_repeat_is_found(self):
        data = bytearray(b"y" * 300)
        gram = b"abcdefgh"
        data[150:158] = gram
        data[230:238] = gram  # 64 bytes after the first copy, inside 128
        found = find_repeat_targets(bytes(data), context_len=128, ngram=8,
                                    n_targets=1000, seed=1)
        self.assertIn(238, found["positions"])


class TestAutoregressiveCorrection(unittest.TestCase):
    def test_generation_does_not_receive_true_answer(self):
        model = DummyCopyModel().eval()
        gen = generate_answer(model, b"zzz", 3, context_len=16)
        self.assertEqual(gen, b"zzz")  # copies its own prefix, never an answer

    def test_teacher_forced_is_a_separate_diagnostic(self):
        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs = []

            def forward(self, ids):
                self.inputs.append(bytes(int(x) for x in ids[0].tolist()))
                return torch.zeros(ids.size(0), ids.size(1), 256)

        zero = bytes(3)
        rec = RecordingModel().eval()
        gen = generate_answer(rec, b"ab", 3, context_len=16)
        self.assertEqual(gen, zero)
        self.assertFalse(any(b"x" in x or b"y" in x or b"z" in x
                             for x in rec.inputs))
        rec2 = RecordingModel().eval()
        teacher_forced_metrics(rec2, b"abxyz", 2, 3, context_len=16)
        # The teacher-forced diagnostic DOES feed the true prefix/answer.
        self.assertTrue(any(b"x" in x for x in rec2.inputs))


class TestRunIdentityAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TMP_AUDIT.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, root: Path, seed: int = 0, budget: int = 1024,
                 identity_ok: bool = True, metrics_ok: bool = True):
        run_dir = root / "run"
        run_dir.mkdir(parents=True)
        ident = {"experiment": "aether-micro-003", "arch": "hybrid",
                 "model_config": {"d_model": 8}, "context_len": 128,
                 "batch_size": 32, "seed": seed,
                 "milestones_train_bytes": [budget]}
        run = {**ident, "bytes_per_step": 256, "total_steps": budget // 256,
               "config_file_sha256": "x"}
        (run_dir / "run.json").write_text(__import__("json").dumps(run))
        summary = {"train_bytes_processed_total": budget,
                   "milestones": {str(budget): {"train_bytes": budget}}}
        (run_dir / "summary.json").write_text(__import__("json").dumps(summary))
        (run_dir / "metrics.jsonl").write_text(
            __import__("json").dumps({"train_bytes": budget}) + "\n"
            if metrics_ok else "")
        payload = {"format": "aether-m003-inference-v1",
                   "config_identity_sha256": (canonical_sha256(run) if identity_ok
                                              else "bad"),
                   "run_identity": run,
                   "metadata": {"train_bytes": budget, "seed": seed},
                   "state_dict": {"w": torch.zeros(1)}}
        torch.save(payload, run_dir / f"milestone_{budget}.weights.pt")
        return run_dir, ident, run

    def test_valid_run_is_valid(self):
        with _KeepTmp() as tmp:
            run_dir, ident, run = self._run_dir(Path(tmp))
            res = validate_completed_run(run_dir, ident, [1024])
            self.assertTrue(res["valid"], res["reasons"])

    def test_identity_mismatch_is_invalid(self):
        with _KeepTmp() as tmp:
            run_dir, ident, run = self._run_dir(Path(tmp))
            bad = dict(ident)
            bad["seed"] = 99
            res = validate_completed_run(run_dir, bad, [1024])
            self.assertFalse(res["valid"])

    def test_files_present_but_empty_metrics_invalid(self):
        with _KeepTmp() as tmp:
            run_dir, ident, run = self._run_dir(Path(tmp), metrics_ok=False)
            res = validate_completed_run(run_dir, ident, [1024])
            self.assertFalse(res["valid"])
            self.assertTrue(any("metrics" in r for r in res["reasons"]))

    def test_weights_metadata_mismatch_invalid(self):
        with _KeepTmp() as tmp:
            run_dir, ident, run = self._run_dir(Path(tmp))
            payload = torch.load(run_dir / "milestone_1024.weights.pt",
                                 weights_only=True)
            payload["metadata"]["train_bytes"] = 1
            torch.save(payload, run_dir / "milestone_1024.weights.pt")
            res = validate_completed_run(run_dir, ident, [1024])
            self.assertFalse(res["valid"])


if __name__ == "__main__":
    unittest.main()
