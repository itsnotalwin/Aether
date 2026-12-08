"""Streaming pipeline + frozen-split tests (offline)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from stream_data import (  # noqa: E402
    GUTENBERG_SOURCES, LEGACY_DOC_IDS, M003_SPLITS, StreamingByteSource,
    cache_location, deterministic_doc_order, extract_gutenberg_body,
    fixture_documents, resolve_document_path, sha256_hex,
)

M003 = Path(__file__).resolve().parent.parent


class TestStreamingSource(unittest.TestCase):
    def _source(self, seed: int = 3, docs=None):
        if docs is None:
            docs = fixture_documents(n_docs=4, doc_bytes=8000, seed=11)
        return StreamingByteSource(documents=docs, batch_size=8, context_len=32,
                                   seed=seed, shuffle_capacity=64)

    def test_batch_shapes_and_shift(self):
        x, y = self._source().next_batch()
        self.assertEqual(tuple(x.shape), (8, 32))
        self.assertEqual(tuple(y.shape), (8, 32))

    def test_windows_never_cross_boundaries(self):
        src = StreamingByteSource(documents=[b"A" * 5000, b"B" * 5000],
                                  batch_size=16, context_len=32, seed=1,
                                  shuffle_capacity=32)
        for _ in range(20):
            x, _ = src.next_batch()
            for row in x.tolist():
                self.assertTrue(all(v == row[0] for v in row))

    def test_cursor_resume_reproduces_stream(self):
        docs = fixture_documents(n_docs=4, doc_bytes=20000, seed=5)
        a = StreamingByteSource(documents=docs, batch_size=8, context_len=32,
                                seed=7, shuffle_capacity=64)
        for _ in range(10):
            a.next_batch()
        state = a.state_dict()
        expected = [a.next_batch() for _ in range(5)]
        b = StreamingByteSource(documents=docs, batch_size=8, context_len=32,
                                seed=7, shuffle_capacity=64)
        b.load_state_dict(state)
        for ex, ey in expected:
            gx, gy = b.next_batch()
            self.assertTrue(torch.equal(ex, gx))
            self.assertTrue(torch.equal(ey, gy))


class TestFrozenSplits(unittest.TestCase):
    def test_split_disjointness(self):
        train = set(M003_SPLITS["train"])
        for other in ("validation", "test", "historical_test"):
            self.assertTrue(train.isdisjoint(M003_SPLITS[other]))
        self.assertTrue(set(M003_SPLITS["validation"]).isdisjoint(
            M003_SPLITS["test"]))

    def test_fresh_test_documents_are_not_m002_test_or_train(self):
        self.assertEqual(set(M003_SPLITS["test"]),
                         {"huckleberry-finn-76", "middlemarch-145"})
        self.assertTrue(set(M003_SPLITS["test"]).isdisjoint(
            set(M003_SPLITS["historical_test"])))
        self.assertTrue(set(M003_SPLITS["test"]).isdisjoint(
            set(M003_SPLITS["train"])))

    def test_no_document_in_two_splits(self):
        seen = {}
        for split, ids in M003_SPLITS.items():
            for d in ids:
                self.assertNotIn(d, seen, f"{d} in {split} and {seen.get(d)}")
                seen[d] = split

    def test_manifest_hashes_and_portable_paths(self):
        manifest = json.loads((M003 / "data" / "manifest.json").read_text(
            encoding="utf-8"))
        self.assertTrue(manifest["integrity"]["split_disjoint_by_doc_id"])
        self.assertEqual(manifest["integrity"]["exact_duplicate_groups"], [])
        self.assertEqual(manifest["integrity"]["cross_split_near_duplicates"], [])
        for rec in manifest["sources"]:
            path = resolve_document_path(rec["id"])
            self.assertTrue(path.exists(), rec["id"])
            self.assertEqual(sha256_hex(path.read_bytes()), rec["raw_sha256"])
            self.assertEqual(
                sha256_hex(extract_gutenberg_body(path.read_bytes())),
                rec["body_sha256"])
            self.assertNotIn(":", rec["cache_path"])  # portable relative path
        self.assertEqual(manifest["experiment"], "aether-micro-003")


if __name__ == "__main__":
    unittest.main()
