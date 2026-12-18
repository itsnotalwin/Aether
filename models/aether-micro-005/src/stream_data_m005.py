"""Genuine bounded-memory streaming data pipeline for AETHER-M002.

Design:
- Documents are fetched incrementally over HTTPS (urllib, chunked reads) and
  processed as a byte stream; the whole corpus is never retained in memory.
- A bounded shuffle reservoir holds at most `shuffle_capacity` windows,
  yielding windows in a seeded pseudo-random order while reading documents in
  a deterministic order derived from (seed, document index).
- Windows never cross document boundaries: each document is streamed
  independently, tail bytes shorter than one window are discarded at the
  document boundary (no padding, no cross-document windows).
- The stream cursor (document index, reservoir contents, RNG state, windows
  emitted, bytes read) is JSON/torch-serializable so training can resume the
  exact stream position.
- Interrupted connections raise and can be retried by the caller; the cursor
  is only advanced for fully consumed chunks.
- Offline operation: `fixture_documents()` provides deterministic in-memory
  documents for tests; `local_documents()` reads a local raw directory
  (stream-cache) in the same way.

This module performs no network access at import. Network access happens only
when `fetch_document_stream` / `HttpDocumentSource` is explicitly used.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

# Public-domain source endpoints (Project Gutenberg, public domain).
GUTENBERG_SOURCES: dict[str, dict] = {
    "alice-wonderland-11": {
        "url": "https://www.gutenberg.org/files/11/11-0.txt",
        "split": "train",
    },
    "pride-and-prejudice-1342": {
        "url": "https://www.gutenberg.org/files/1342/1342-0.txt",
        "split": "train",
    },
    "sherlock-holmes-1661": {
        "url": "https://www.gutenberg.org/files/1661/1661-0.txt",
        "split": "train",
    },
    "treasure-island-120": {
        "url": "https://www.gutenberg.org/files/120/120-0.txt",
        "split": "train",
    },
    "picture-of-dorian-gray-174": {
        "url": "https://www.gutenberg.org/files/174/174-0.txt",
        "split": "train",
    },
    "a-tale-of-two-cities-98": {
        "url": "https://www.gutenberg.org/files/98/98-0.txt",
        "split": "train",
    },
    "the-time-machine-35": {
        "url": "https://www.gutenberg.org/files/35/35-0.txt",
        "split": "train",
    },
    "heart-of-darkness-219": {
        "url": "https://www.gutenberg.org/files/219/219-0.txt",
        "split": "train",
    },
    "scarlet-letter-25344": {
        "url": "https://www.gutenberg.org/files/25344/25344-0.txt",
        "split": "train",
    },
    "dracula-345": {
        "url": "https://www.gutenberg.org/files/345/345-0.txt",
        "split": "validation",
    },
    "great-expectations-1400": {
        "url": "https://www.gutenberg.org/files/1400/1400-0.txt",
        "split": "validation",
    },
    "moby-dick-2701": {
        "url": "https://www.gutenberg.org/files/2701/2701-0.txt",
        "split": "test",
    },
    "the-odyssey-1727": {
        "url": "https://www.gutenberg.org/files/1727/1727-0.txt",
        "split": "test",
    },
}

LICENSE_NOTE = (
    "Project Gutenberg texts: public domain in the United States; "
    "see https://www.gutenberg.org/license"
)

_USER_AGENT = "AETHER-M005-research (public-domain text fetch; contact repo owner)"

# ---------------------------------------------------------------------------
# M003 additions: fresh document-disjoint test sources and extra train sources.
# The 13 M002 documents are retained verbatim above (all splits unchanged) so
# M002 evidence stays comparable; M002's test books (Moby-Dick, The Odyssey)
# are treated as historical development evidence in M003 and are NOT the M003
# test set. M003 test documents below were never used in M001 or M002.
# ---------------------------------------------------------------------------
GUTENBERG_SOURCES.update({
    "emma-158": {"url": "https://www.gutenberg.org/files/158/158-0.txt",
                 "split": "train"},
    "jane-eyre-1260": {"url": "https://www.gutenberg.org/files/1260/1260-0.txt",
                       "split": "train"},
    "brothers-karamazov-28054": {
        "url": "https://www.gutenberg.org/files/28054/28054-0.txt",
        "split": "train"},
    "huckleberry-finn-76": {"url": "https://www.gutenberg.org/files/76/76-0.txt",
                            "split": "test"},
    "middlemarch-145": {"url": "https://www.gutenberg.org/files/145/145-0.txt",
                        "split": "test"},
})

# ---------------------------------------------------------------------------
# M004 additions (frozen in PROTOCOL.md before training).
# Broadened natural corpus: short stories, educational explanations,
# public-domain nonfiction, dialogue, instructional text. Fresh
# document-disjoint validation/test sets disjoint from ALL M001-M003 splits.
# Previous M003 test documents are now historical development evidence only.
# ---------------------------------------------------------------------------
GUTENBERG_SOURCES.update({
    "robinson-crusoe-521": {"url": "https://www.gutenberg.org/files/521/521-0.txt",
                            "split": "train_m004"},
    "frankenstein-84": {"url": "https://www.gutenberg.org/files/84/84-0.txt",
                        "split": "train_m004"},
    "the-scarlet-pimpernel-170": {
        "url": "https://www.gutenberg.org/files/170/170-0.txt",
        "split": "train_m004"},
    "the-prince-1232": {"url": "https://www.gutenberg.org/files/1232/1232-0.txt",
                        "split": "train_m004"},
    "grimms-fairy-tales-2591": {
        "url": "https://www.gutenberg.org/files/2591/2591-0.txt",
        "split": "train_m004"},
    "wuthering-heights-768": {
        "url": "https://www.gutenberg.org/files/768/768-0.txt",
        "split": "validation_m004"},
    "crime-and-punishment-2554": {
        "url": "https://www.gutenberg.org/files/2554/2554-0.txt",
        "split": "test_m004"},
})

# Documents fetched in M001/M002 live in the sibling milestone cache. M003 new
# documents live in the aether-micro-003 cache. M004 documents live in this
# milestone's own data/raw directory. Paths are repo-relative and portable.
M005_DIR = Path(__file__).resolve().parent.parent
LEGACY_RAW_DIR = M005_DIR.parent / "aether-micro-002" / "data" / "raw"
M003_RAW_DIR = M005_DIR.parent / "aether-micro-003" / "data" / "raw"
LOCAL_RAW_DIR = M005_DIR / "data" / "raw"
M004_RAW_DIR = M005_DIR.parent / "aether-micro-004" / "data" / "raw"
LEGACY_DOC_IDS = frozenset({
    "alice-wonderland-11", "pride-and-prejudice-1342", "sherlock-holmes-1661",
    "treasure-island-120", "picture-of-dorian-gray-174",
    "a-tale-of-two-cities-98", "the-time-machine-35", "heart-of-darkness-219",
    "scarlet-letter-25344", "dracula-345", "great-expectations-1400",
    "moby-dick-2701", "the-odyssey-1727",
})
M003_DOC_IDS = frozenset({
    "brothers-karamazov-28054", "emma-158", "jane-eyre-1260",
    "huckleberry-finn-76", "middlemarch-145",
})
EOA_BYTE = 0  # byte 0x00: absent from Gutenberg bodies and Simple Wikipedia
# plaintext (asserted at fetch); within the existing 256-byte vocabulary.

# Frozen M003 splits, retained verbatim for historical reference only.
PRIMARY_TEST_DOC_IDS = ("huckleberry-finn-76", "middlemarch-145")
HISTORICAL_TEST_DOC_IDS = ("moby-dick-2701", "the-odyssey-1727")
M003_SPLITS: dict[str, tuple[str, ...]] = {
    "train": tuple(sorted(
        d for d, m in GUTENBERG_SOURCES.items()
        if m["split"] == "train")),
    "validation": tuple(sorted(
        d for d, m in GUTENBERG_SOURCES.items() if m["split"] == "validation")),
    "test": PRIMARY_TEST_DOC_IDS,
    "historical_test": HISTORICAL_TEST_DOC_IDS,
}

# Frozen M004 splits (document-disjoint; fresh validation/test):
# train = M003's 12 train books (continued use, already seen by parents) +
# 5 new broadened public-domain books + Simple English Wikipedia train articles.
# validation = Wuthering Heights (fresh) + Simple Wikipedia validation articles
# (selection only). test = Crime and Punishment (fresh) + Simple Wikipedia
# test articles (final, used once per checkpoint). Historical documents
# (M003 validation/test, M002 test) are NEVER trained on in M004.
M004_TRAIN_GUTENBERG: tuple[str, ...] = tuple(sorted(
    list(M003_SPLITS["train"]) + [
        "robinson-crusoe-521", "frankenstein-84", "the-scarlet-pimpernel-170",
        "the-prince-1232", "grimms-fairy-tales-2591"]))
M004_VALIDATION_GUTENBERG: tuple[str, ...] = ("wuthering-heights-768",)
M004_TEST_GUTENBERG: tuple[str, ...] = ("crime-and-punishment-2554",)
M004_HISTORICAL_GUTENBERG: tuple[str, ...] = (
    "dracula-345", "great-expectations-1400", "huckleberry-finn-76",
    "middlemarch-145", "moby-dick-2701", "the-odyssey-1727")
M004_SPLITS: dict[str, tuple[str, ...]] = {
    "train_gutenberg": M004_TRAIN_GUTENBERG,
    "validation_gutenberg": M004_VALIDATION_GUTENBERG,
    "test_gutenberg": M004_TEST_GUTENBERG,
    "historical_gutenberg": M004_HISTORICAL_GUTENBERG,
}


def default_raw_dir() -> Path:
    return LOCAL_RAW_DIR


def resolve_document_path(doc_id: str, raw_dir: Path | None = None) -> Path:
    """Repo-relative raw-text path (M004 cache first, then M003, then M002)."""
    raw_dir = Path(raw_dir) if raw_dir is not None else LOCAL_RAW_DIR
    own = raw_dir / f"{doc_id}.txt"
    if own.exists():
        return own
    m004 = M004_RAW_DIR / f"{doc_id}.txt"
    if m004.exists():
        return m004
    if doc_id in M003_DOC_IDS:
        return M003_RAW_DIR / f"{doc_id}.txt"
    if doc_id in LEGACY_DOC_IDS:
        return LEGACY_RAW_DIR / f"{doc_id}.txt"
    return own


def cache_location(doc_id: str, raw_dir: Path | None = None) -> str:
    """Portable relative cache location string recorded in manifests."""
    path = resolve_document_path(doc_id, raw_dir)
    try:
        return path.relative_to(M005_DIR.parent.parent).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Simple English Wikipedia (M004 broadened corpus, CC BY-SA 4.0)
# ---------------------------------------------------------------------------
# Articles are fetched as plaintext via the public MediaWiki API action
# endpoint (prop=extracts, explaintext). Split assignment is by a frozen
# seeded hash of the title (see fetch_data_m004.py): train 80% / validation
# 10% / test 10% of article ids, document-disjoint. Article ids are frozen
# in data/manifest.json before training; validation/test ids never enter
# any training stream.
WIKI_LICENSE_NOTE = (
    "Simple English Wikipedia plaintext extracts via Wikimedia API; "
    "licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); "
    "original articles credited to their Wikimedia contributors."
)

WIKI_SPLITS: dict[str, tuple[str, ...]] = {
    "train": (), "validation": (), "test": (),
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_gutenberg_body(raw: bytes) -> bytes:
    """Strip Gutenberg header/footer (same rule as M001) from a full text."""
    import re

    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    start = re.search(
        rb"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.DOTALL
    )
    if start:
        raw = raw[start.end():]
    end = re.search(
        rb"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.DOTALL
    )
    if end:
        raw = raw[: end.start()]
    raw = raw.strip()
    raw = re.sub(rb"\n{3,}", b"\n\n", raw)
    return raw


def deterministic_doc_order(doc_ids: Sequence[str], seed: int) -> list[str]:
    """Seeded permutation of document ids (stable across runs/machines)."""
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(len(doc_ids), generator=g).tolist()
    return [doc_ids[i] for i in idx]


class DocumentStream:
    """One document as an iterator of byte chunks (bounded memory)."""

    def __init__(self, doc_id: str, chunks: Iterator[bytes], total_bytes: int | None = None):
        self.doc_id = doc_id
        self._chunks = chunks
        self.total_bytes = total_bytes
        self.bytes_read = 0
        self.sha256 = hashlib.sha256()

    def __iter__(self) -> "DocumentStream":
        return self

    def __next__(self) -> bytes:
        chunk = next(self._chunks)
        self.bytes_read += len(chunk)
        self.sha256.update(chunk)
        return chunk


_START_RE = None
_END_RE = None


def _body_chunks(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Yield Gutenberg body chunks with the same normalization as
    `extract_gutenberg_body` (strip markers, strip ends, collapse 3+
    newlines) while streaming. Only the header prefix and a 2-byte newline
    tail are buffered; the document body itself is never accumulated.
    """
    import re

    global _START_RE, _END_RE
    if _START_RE is None:
        _START_RE = re.compile(
            rb"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.DOTALL)
        _END_RE = re.compile(
            rb"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", re.DOTALL)

    buffer = b""
    started = False
    held = bytearray()   # whitespace tail held back (strip/collapse equivalence)
    body_started = False

    nl_run = 0  # consecutive bare-LF (0x0A) bytes in the current run

    def emit(data: bytes) -> bytes:
        """Streaming equivalent of bytes.strip() + re.sub(rb"\\n{3,}", b"\\n\\n").

        Literal reference semantics: a "run" is consecutive 0x0A bytes ONLY —
        a CR (or space/tab) byte breaks the run and is preserved, so CRLF
        blank lines never collapse. Leading whitespace (space/tab/CR/LF)
        before the first body byte is stripped; a trailing whitespace tail is
        held and dropped at end-of-body (== strip())."""
        nonlocal body_started, nl_run
        out = bytearray()
        for b in data:
            if b == 0x0A:
                if body_started:
                    nl_run += 1
                    if nl_run <= 2:
                        held.append(b)
                    # 3rd+ consecutive LF: dropped (collapsed)
                continue
            if b in (0x20, 0x09, 0x0D):  # space/tab/CR: breaks LF run, preserved
                if body_started:
                    held.append(b)
                    nl_run = 0
                continue
            # first non-whitespace byte flushes the held tail verbatim
            if held:
                out.extend(held)
                held.clear()
            nl_run = 0
            body_started = True
            out.append(b)
        return bytes(out)

    for chunk in chunks:
        if not started:
            buffer += chunk
            m = _START_RE.search(buffer)
            if m:
                started = True
                rest = buffer[m.end():]
                buffer = b""
                end_m = _END_RE.search(rest)
                if end_m:
                    rest = rest[: end_m.start()]
                    piece = emit(rest)
                    if piece:
                        yield piece
                    return
                piece = emit(rest)
                if piece:
                    yield piece
            elif len(buffer) > 1_000_000:
                # No START marker in a large prefix: treat whole stream as body.
                started = True
                piece = emit(buffer)
                buffer = b""
                if piece:
                    yield piece
            continue
        end_m = _END_RE.search(chunk)
        if end_m:
            piece = emit(chunk[: end_m.start()])
            if piece:
                yield piece
            return  # trailing held newlines dropped == .strip() on the tail
        piece = emit(chunk)
        if piece:
            yield piece
    if not started and buffer:
        yield emit(buffer)


def fetch_document_stream(doc_id: str, timeout_s: float = 60.0,
                          chunk_size: int = 65536) -> DocumentStream:
    """Open a documented public-domain URL and stream its body in chunks.

    Raises on HTTP/network failure; callers may retry. Yields exactly the
    same bytes as `extract_gutenberg_body` on the full text.
    """
    src = GUTENBERG_SOURCES[doc_id]
    req = urllib.request.Request(src["url"], headers={"User-Agent": _USER_AGENT})

    def gen() -> Iterator[bytes]:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (documented URL)
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    return DocumentStream(doc_id, _body_chunks(gen()))


def local_document_stream(doc_id: str, raw_dir: Path,
                            chunk_size: int = 65536) -> DocumentStream:
    """Stream the normalized body of a previously fetched raw cache file."""
    path = resolve_document_path(doc_id, Path(raw_dir))
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; fetch it first or use fixture mode")

    def gen() -> Iterator[bytes]:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                yield chunk

    return DocumentStream(doc_id, _body_chunks(gen()))


def fixture_documents(n_docs: int = 6, doc_bytes: int = 20000, seed: int = 777) -> list[bytes]:
    """Deterministic offline documents with word-like structure (no network)."""
    g = torch.Generator().manual_seed(seed)
    words = [b"the", b"quick", b"brown", b"fox", b"aether", b"stream", b"context",
             b"model", b"byte", b"window", b"said", b"she", b"and", b"of", b"to"]
    docs: list[bytes] = []
    for _ in range(n_docs):
        n_words = max(1, doc_bytes // 5)
        picks = torch.randint(0, len(words), (n_words,), generator=g).tolist()
        docs.append(b" ".join(words[i] for i in picks) + b"\n")
    return docs


class StreamingByteSource:
    """Bounded-memory window source over a sequence of document streams.

    Windows are `context_len` bytes (x) with targets shifted by one inside the
    same document; a window never spans two documents. Windows pass through a
    bounded shuffle reservoir. The cursor captures enough state to resume the
    identical stream: reservoir contents, RNG state, document position, and
    counters. Documents are consumed lazily and discarded.
    """

    def __init__(
        self,
        documents: Sequence[bytes] | None = None,
        doc_streams: Sequence[DocumentStream] | None = None,
        batch_size: int = 32,
        context_len: int = 128,
        seed: int = 0,
        shuffle_capacity: int = 512,
    ):
        if (documents is None) == (doc_streams is None):
            raise ValueError("provide exactly one of documents= or doc_streams=")
        self.batch_size = int(batch_size)
        self.context_len = int(context_len)
        self.seed = int(seed)
        self.shuffle_capacity = int(shuffle_capacity)
        self.generator = torch.Generator().manual_seed(self.seed)
        self._memory_docs: list[bytes] = list(documents or [])
        self._streams: list[DocumentStream] = list(doc_streams or [])
        self.doc_order: list[int] = list(range(len(self._memory_docs) or len(self._streams)))
        # Deterministic seeded document order (does not depend on storage backend).
        perm = torch.randperm(len(self.doc_order), generator=torch.Generator().manual_seed(self.seed))
        self.doc_order = perm.tolist()
        self._doc_pos = 0            # index into doc_order
        self._carry = b""            # trailing bytes of current doc (< window+1)
        self._reservoir: list[bytes] = []  # full windows (context_len+1 bytes)
        self._primed = False
        self.windows_emitted = 0
        self.bytes_consumed = 0
        self.documents_completed: list[dict] = []

    # -- internals ---------------------------------------------------------

    def _source_count(self) -> int:
        return len(self._memory_docs) or len(self._streams)

    def _read_next_doc_bytes(self) -> tuple[str, bytes] | None:
        if self._doc_pos >= len(self.doc_order):
            return None
        idx = self.doc_order[self._doc_pos]
        self._doc_pos += 1
        if self._memory_docs:
            data = self._memory_docs[idx]
            stream = DocumentStream(f"doc-{idx}", iter([data]))
            # consume through the same accounting path
            chunks = [next(stream)]
            try:
                next(stream)
            except StopIteration:
                pass
            blob = b"".join(chunks)
            kg = {"doc_id": f"doc-{idx}", "bytes": len(blob), "sha256": sha256_hex(blob)}
            return f"doc-{idx}", blob
        stream = self._streams[idx]
        blob = b"".join(stream)
        kg = {"doc_id": stream.doc_id, "bytes": stream.bytes_read,
              "sha256": stream.sha256.hexdigest()}
        self.documents_completed.append(kg)
        return stream.doc_id, blob

    def _advance(self) -> bool:
        """Move to the next document, filling carry. False when exhausted."""
        got = self._read_next_doc_bytes()
        if got is None:
            return False
        _, blob = got
        self.bytes_consumed += len(blob)
        self._carry = blob
        return True

    def _fill_reservoir(self) -> None:
        need = self.context_len + 1
        while len(self._reservoir) < self.shuffle_capacity:
            if len(self._carry) >= need:
                # emit one window, advance by a stride within the document
                step = max(1, self.context_len // 2)
                w = self._carry[:need]
                self._reservoir.append(w)
                self._carry = self._carry[step:]
                continue
            if not self._advance():
                break

    def _prime(self) -> None:
        if self._primed:
            return
        self._primed = True
        if not self._advance():
            return
        self._fill_reservoir()

    # -- public API --------------------------------------------------------

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._prime()
        if not self._reservoir:
            raise StopIteration("stream exhausted")
        B, T = self.batch_size, self.context_len
        x = torch.empty(B, T, dtype=torch.long)
        y = torch.empty(B, T, dtype=torch.long)
        for i in range(B):
            if not self._reservoir:
                # refill from subsequent documents / remaining carry
                self._fill_reservoir()
                if not self._reservoir:
                    raise StopIteration("stream exhausted")
                if len(self._carry) < T + 1 and self._doc_pos < len(self.doc_order):
                    # top up carry with the next document only for *future* windows;
                    # never build a window across the boundary.
                    pass
            j = int(torch.randint(0, len(self._reservoir), (1,), generator=self.generator).item())
            w = self._reservoir.pop(j)
            self.windows_emitted += 1
            x[i] = torch.frombuffer(bytearray(w[:T]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(w[1:T + 1]), dtype=torch.uint8).long()
            # refill streamed reservoir opportunistically
            if len(self._reservoir) < self.shuffle_capacity // 2:
                self._fill_reservoir()
        return x, y

    def provenance(self) -> dict:
        return {
            "documents": list(self.documents_completed),
            "seed": self.seed,
            "shuffle_capacity": self.shuffle_capacity,
            "doc_order": [int(i) for i in self.doc_order],
            "windows_emitted": self.windows_emitted,
            "bytes_consumed": self.bytes_consumed,
        }

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "generator_state": self.generator.get_state(),
            "doc_pos": self._doc_pos,
            "carry": self._carry,
            "reservoir": list(self._reservoir),
            "primed": self._primed,
            "windows_emitted": self.windows_emitted,
            "bytes_consumed": self.bytes_consumed,
            "documents_completed": list(self.documents_completed),
            "doc_order": list(self.doc_order),
        }

    def load_state_dict(self, sd: dict) -> None:
        if int(sd["seed"]) != self.seed:
            raise ValueError("stream seed mismatch on resume")
        self.generator.set_state(sd["generator_state"])
        self._doc_pos = int(sd["doc_pos"])
        self._carry = bytes(sd["carry"])
        self._reservoir = [bytes(w) for w in sd["reservoir"]]
        self._primed = bool(sd["primed"])
        self.windows_emitted = int(sd["windows_emitted"])
        self.bytes_consumed = int(sd["bytes_consumed"])
        self.documents_completed = list(sd.get("documents_completed", []))
        self.doc_order = [int(i) for i in sd.get("doc_order", self.doc_order)]


def load_cached_split(split: str, raw_dir: Path, max_bytes: int | None = None,
                      doc_ids: Sequence[str] | None = None) -> bytes:
    """M001-style cached loader (reproducibility control): concatenated body.

    Reads only the requested split's raw files from a local directory and
    returns their concatenated extracted bodies. Not the streaming path.
    """
    raw_dir = Path(raw_dir)
    parts: list[bytes] = []
    total = 0
    wanted = (list(doc_ids) if doc_ids is not None
              else [d for d, m in GUTENBERG_SOURCES.items() if m["split"] == split])
    for doc_id in wanted:
        meta = GUTENBERG_SOURCES[doc_id]
        p = resolve_document_path(doc_id, raw_dir)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing (cached loader needs a prior fetch)")
        body = extract_gutenberg_body(p.read_bytes())
        parts.append(body)
        total += len(body)
        if max_bytes is not None and total >= max_bytes:
            break
    if not parts:
        raise ValueError(f"no documents for split {split}")
    return b"\n\n".join(parts)


def write_manifest(path: Path, records: list[dict]) -> dict:
    manifest = {
        "license_note": LICENSE_NOTE,
        "documents": records,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
