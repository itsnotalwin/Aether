"""Data pipeline tests: extraction, splits, sampler determinism."""
import shutil
import sys
import unittest
import uuid
from pathlib import Path


def _workspace_tempdir() -> Path:
    # System temp is sandbox-denied on this Windows host; use a workspace-local
    # scratch dir instead (cleaned up by the caller).
    base = Path(__file__).resolve().parents[1] / "tests" / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    p = base / uuid.uuid4().hex[:12]
    p.mkdir(parents=True)
    return p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import (  # noqa: E402
    SPLIT_OF,
    ByteWindowSampler,
    extract_gutenberg_body,
    fixture_corpus,
    load_split,
    sha256_hex,
)


class TestExtraction(unittest.TestCase):
    def test_strips_header_footer(self):
        raw = (b"junk header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
               b"Hello world.\n\n\n\nNext.\n"
               b"*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicense junk")
        body = extract_gutenberg_body(raw)
        self.assertEqual(body, b"Hello world.\n\nNext.")

    def test_strips_bom(self):
        body = extract_gutenberg_body(b"\xef\xbb\xbfHello")
        self.assertEqual(body, b"Hello")


class TestSplits(unittest.TestCase):
    def test_disjoint_assignment(self):
        self.assertEqual(len(set(SPLIT_OF)), len(SPLIT_OF))
        splits = set(SPLIT_OF.values())
        self.assertEqual(splits, {"train", "validation", "test"})

    def test_load_split_disjoint_docs(self):
        root = _workspace_tempdir()
        try:
            (root / "raw").mkdir()
            for doc_id in SPLIT_OF:
                (root / "raw" / f"{doc_id}.txt").write_bytes(
                    f"*** START OF THE PROJECT GUTENBERG EBOOK ***\n"
                    f"BODY-{doc_id}\n*** END OF THE PROJECT GUTENBERG EBOOK ***".encode()
                )
            train = load_split("train", root)
            test = load_split("test", root)
            self.assertIn(b"BODY-alice-wonderland-11", train)
            self.assertNotIn(b"BODY-frankenstein-84", train)
            self.assertIn(b"BODY-frankenstein-84", test)
            self.assertNotIn(b"BODY-alice-wonderland-11", test)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestSampler(unittest.TestCase):
    def test_deterministic_same_seed(self):
        corpus = fixture_corpus(4096, seed=7)
        s1 = ByteWindowSampler(corpus, 8, 32, seed=5)
        s2 = ByteWindowSampler(corpus, 8, 32, seed=5)
        for _ in range(3):
            x1, y1 = s1.next_batch()
            x2, y2 = s2.next_batch()
            self.assertTrue((x1 == x2).all())
            self.assertTrue((y1 == y2).all())

    def test_shift_correctness(self):
        corpus = bytes(range(256)) * 20
        s = ByteWindowSampler(corpus, 4, 16, seed=1)
        x, y = s.next_batch()
        # y[t] must equal the corpus byte after x[t] for every row
        for i in range(4):
            row_x = bytes(int(v) for v in x[i].tolist())
            row_y = bytes(int(v) for v in y[i].tolist())
            start = corpus.find(row_x)
            self.assertGreaterEqual(start, 0)
            self.assertEqual(row_y, corpus[start + 1:start + 17])

    def test_state_roundtrip(self):
        corpus = fixture_corpus(4096, seed=7)
        s = ByteWindowSampler(corpus, 8, 32, seed=5)
        s.next_batch()
        sd = s.state_dict()
        a = s.next_batch()
        s.load_state_dict(sd)
        b = s.next_batch()
        self.assertTrue((a[0] == b[0]).all())
        self.assertTrue((a[1] == b[1]).all())

    def test_fixture_deterministic(self):
        a = fixture_corpus(1024, seed=3)
        b = fixture_corpus(1024, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(sha256_hex(a), sha256_hex(b))


if __name__ == "__main__":
    unittest.main()
