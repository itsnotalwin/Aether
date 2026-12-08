"""Regression tests for the two M003 close-out defects fixed after training.

1. evaluate.verify_identity used to hash the WHOLE run.json against the
   checkpoint's config_identity_sha256. That hash is defined (see
   checkpoints.config_identity) over the frozen run_identity subset only;
   run.json also carries runtime fields (started_at_unix, environment,
   total_steps, ...) that legitimately differ, so the old check failed
   every genuine checkpoint. The fix extracts the subset first.

2. aggregate._distance_ge64_exact used to not exist (NameError), so criteria
   could not be computed from the real evaluation schema. The implementation
   pools exact_items/n_items over distance buckets >= 64 bytes.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aggregate import _distance_ge64_exact  # noqa: E402
from audit import canonical_sha256  # noqa: E402
from evaluate import verify_identity  # noqa: E402

TMP = Path(__file__).resolve().parent.parent / "tests" / "_tmp" / "closeout"
_CASE = [0]


class _KeepTmp:
    def __enter__(self):
        import shutil
        _CASE[0] += 1
        d = TMP / f"case{_CASE[0]}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def __exit__(self, *exc):
        return False


RUN_IDENTITY = {
    "experiment": "aether-micro-003",
    "arch": "hybrid",
    "condition": "mixed",
    "model_config": {"d_model": 128, "context_len": 128},
    "seed": 1,
    "milestones_train_bytes": [1_000_000, 5_000_000, 10_000_000],
}


def _meta(run_identity, hash_over: dict) -> dict:
    return {
        "arch": run_identity["arch"],
        "seed": run_identity["seed"],
        "model_config": run_identity["model_config"],
        "run_identity": run_identity,
        "config_identity_sha256": canonical_sha256(hash_over),
    }


def _write_run_json(d: Path, run: dict) -> None:
    (d / "run.json").write_text(json.dumps(run), encoding="utf-8")


class TestVerifyIdentitySubsetHash(unittest.TestCase):
    def test_runtime_fields_do_not_break_subset_hash(self):
        """run.json = run_identity subset + runtime fields must validate.

        This is the exact regression: hashing the whole run.json (old code)
        yields a different digest than hashing the subset (checkpoint code).
        """
        with _KeepTmp() as d:
            run = dict(RUN_IDENTITY)
            run.update({
                "started_at_unix": 1796748638.1460247,
                "environment": {"python": "3.x", "platform": "win32"},
                "total_steps": 2441,
                "val_bytes": 12345,
                "val_sha256": "deadbeef",
            })
            _write_run_json(d, run)
            meta = _meta(RUN_IDENTITY, RUN_IDENTITY)
            res = verify_identity(d / "best.weights.pt", meta)
            self.assertTrue(res["validated"], res)
            self.assertTrue(res["checks"]["run_identity_subset_present"])
            self.assertTrue(res["checks"]["config_identity"])

    def test_full_run_json_hash_would_not_match(self):
        """Pins the failure mode: the old whole-file hash never matched."""
        run = dict(RUN_IDENTITY)
        run["started_at_unix"] = 1796748638.1460247
        self.assertNotEqual(canonical_sha256(run),
                            canonical_sha256(RUN_IDENTITY))

    def test_tampered_subset_field_still_fails(self):
        """The fix must not turn validation into a rubber stamp."""
        with _KeepTmp() as d:
            run = dict(RUN_IDENTITY)
            run["seed"] = 99  # tampered subset field
            run["started_at_unix"] = 1796748638.1460247
            _write_run_json(d, run)
            meta = _meta(RUN_IDENTITY, RUN_IDENTITY)
            res = verify_identity(d / "best.weights.pt", meta)
            self.assertFalse(res["validated"])
            self.assertFalse(res["checks"]["config_identity"])
            self.assertFalse(res["checks"]["run_identity_subset_present"])

    def test_missing_run_json_fails(self):
        with _KeepTmp() as d:
            meta = _meta(RUN_IDENTITY, RUN_IDENTITY)
            res = verify_identity(d / "best.weights.pt", meta)
            self.assertFalse(res["validated"])


def _ret(by_distance: dict) -> dict:
    return {"eval_in_distribution": {"by_distance": by_distance}}


class TestDistanceGe64Pooling(unittest.TestCase):
    def test_pools_only_ge64_buckets_item_weighted(self):
        ret = _ret({
            "0-31": {"n_items": 64, "exact_items": 64},
            "32-63": {"n_items": 64, "exact_items": 32},
            "64-95": {"n_items": 64, "exact_items": 16},
            "96-127": {"n_items": 32, "exact_items": 16},
        })
        # (16 + 16) / (64 + 32) = 1/3, NOT mean of bucket rates (0.25+0.5)/2.
        self.assertAlmostEqual(_distance_ge64_exact(ret), 1 / 3)

    def test_no_ge64_buckets_returns_none(self):
        ret = _ret({"0-31": {"n_items": 10, "exact_items": 5}})
        self.assertIsNone(_distance_ge64_exact(ret))

    def test_missing_structure_returns_none(self):
        self.assertIsNone(_distance_ge64_exact({}))
        self.assertIsNone(_distance_ge64_exact(None))

    def test_zero_exact(self):
        ret = _ret({
            "64-95": {"n_items": 64, "exact_items": 0},
            "96-127": {"n_items": 64, "exact_items": 0},
        })
        self.assertEqual(_distance_ge64_exact(ret), 0.0)


if __name__ == "__main__":
    unittest.main()
