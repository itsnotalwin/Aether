"""Streaming pipeline tests: boundaries, cursor resume, bounded reservoir."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from stream_data import (  # noqa: E402
    StreamingByteSource,
    deterministic_doc_order,
    fixture_documents,
)


class TestStreamingSource(unittest.TestCase):
    def _source(self, seed: int = 3, docs=None, **kw) -> StreamingByteSource:
        if docs is None:
            docs = fixture_documents(n_docs=4, doc_bytes=8000, seed=11)
        return StreamingByteSource(documents=docs, batch_size=8, context_len=32,
                                   seed=seed, shuffle_capacity=64, **kw)

    def test_batch_shapes_and_shift(self):
        src = self._source()
        x, y = src.next_batch()
        self.assertEqual(tuple(x.shape), (8, 32))
        self.assertEqual(tuple(y.shape), (8, 32))
        self.assertGreaterEqual(int(x.min()), 0)
        self.assertLessEqual(int(x.max()), 255)

    def test_windows_never_cross_boundaries(self):
        # Two tiny documents with disjoint alphabets; a crossing window would
        # contain bytes from both. Every emitted window must be monochromatic.
        doc_a = b"A" * 5000
        doc_b = b"B" * 5000
        src = StreamingByteSource(documents=[doc_a, doc_b], batch_size=16,
                                  context_len=32, seed=1, shuffle_capacity=32)
        for _ in range(20):
            x, _ = src.next_batch()
            for row in x.tolist():
                self.assertTrue(all(v == row[0] for v in row),
                                "window crosses document boundary")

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
        for exp_x, exp_y in expected:
            got_x, got_y = b.next_batch()
            self.assertTrue(torch.equal(exp_x, got_x))
            self.assertTrue(torch.equal(exp_y, got_y))

    def test_reservoir_bounded(self):
        src = self._source()
        for _ in range(30):
            src.next_batch()
            self.assertLessEqual(len(src._reservoir), src.shuffle_capacity)

    def test_deterministic_doc_order(self):
        ids = ["a", "b", "c", "d", "e"]
        self.assertEqual(deterministic_doc_order(ids, 42),
                         deterministic_doc_order(ids, 42))
        self.assertEqual(sorted(deterministic_doc_order(ids, 42)), ids)

    def test_provenance_records(self):
        src = self._source()
        for _ in range(40):
            try:
                src.next_batch()
            except StopIteration:
                break
        prov = src.provenance()
        self.assertEqual(prov["seed"], 3)
        self.assertLessEqual(prov["shuffle_capacity"], 512)


if __name__ == "__main__":
    unittest.main()
