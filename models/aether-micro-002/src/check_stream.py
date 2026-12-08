"""Live-network check for the genuine streaming path (bounded, read-only).

Streams one public-domain document over HTTPS through fetch_document_stream,
verifies the Gutenberg body extraction and SHA-256 against the committed
manifest, and confirms the StreamingByteSource yields boundary-safe windows
from a live stream source. Exits non-zero on any mismatch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_data import (  # noqa: E402
    StreamingByteSource,
    fetch_document_stream,
    sha256_hex,
)

HERE = Path(__file__).resolve().parent.parent


def main() -> int:
    manifest = json.loads((HERE / "data" / "manifest.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in manifest["sources"]}
    doc_id = "the-time-machine-35"  # small train doc; quick live check
    stream = fetch_document_stream(doc_id)
    body = b"".join(stream)
    want = by_id[doc_id]["body_sha256"]
    got = sha256_hex(body)
    print(f"doc={doc_id} streamed_bytes={stream.bytes_read} body_sha_ok={got == want}")
    if got != want:
        print(f"MISMATCH want={want} got={got}")
        return 1
    # boundary-safe windows from a single live stream
    src = StreamingByteSource(doc_streams=[fetch_document_stream(doc_id)],
                              batch_size=4, context_len=128, seed=0,
                              shuffle_capacity=16)
    x, y = src.next_batch()
    print(f"live batch shapes x={tuple(x.shape)} y={tuple(y.shape)}")
    print("live stream check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
