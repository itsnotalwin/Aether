"""One-time M002 corpus fetch into a local streaming cache + manifest.

Downloads each documented public-domain Gutenberg text listed in
GUTENBERG_SOURCES (train/validation/test), writes the raw bytes to
data/raw/<id>.txt (gitignored), and records per-document URL, split, byte
length, body byte length, and SHA-256 in data/manifest.json (committed).
Training/evaluation afterwards can stream from these cache files
incrementally (`--prefer-cache`) or re-stream from the network; the manifest
pins the exact bytes used.

Also performs data-integrity checks and writes them into the manifest:
- exact-duplicate detection across documents (SHA-256 of body),
- near-duplicate screening via 2KB-block sampling Jaccard similarity between
  every pair of documents in different splits (flag threshold 0.5),
- split disjointness by document id.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_data import (  # noqa: E402
    GUTENBERG_SOURCES,
    LICENSE_NOTE,
    _USER_AGENT,
    extract_gutenberg_body,
    sha256_hex,
)

HERE = Path(__file__).resolve().parent.parent
NEAR_DUP_BLOCK = 2048
NEAR_DUP_THRESHOLD = 0.5


def fetch_one(doc_id: str, url: str, timeout_s: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (documented URLs)
        return resp.read()


def block_fingerprint(data: bytes, block: int = NEAR_DUP_BLOCK) -> set[str]:
    """Set of SHA-256 block hashes over non-overlapping blocks (sampled)."""
    out: set[str] = set()
    for i in range(0, max(0, len(data) - block + 1), block):
        out.add(sha256_hex(data[i:i + block]))
    return out


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def integrity_report(bodies: dict[str, bytes], splits: dict[str, str]) -> dict:
    """Exact-duplicate and near-duplicate checks across splits."""
    by_hash: dict[str, list[str]] = {}
    for doc_id, body in bodies.items():
        by_hash.setdefault(sha256_hex(body), []).append(doc_id)
    exact_dups = [ids for ids in by_hash.values() if len(ids) > 1]
    fps = {d: block_fingerprint(b) for d, b in bodies.items()}
    near: list[dict] = []
    ids = sorted(bodies)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            sim = jaccard(fps[a], fps[b])
            if sim >= NEAR_DUP_THRESHOLD and splits[a] != splits[b]:
                near.append({"docs": [a, b], "splits": [splits[a], splits[b]],
                             "block_jaccard": sim})
    return {
        "exact_duplicate_groups": exact_dups,
        "cross_split_near_duplicates": near,
        "near_dup_method": f"2KB-block SHA-256 fingerprint Jaccard, threshold {NEAR_DUP_THRESHOLD}",
        "split_disjoint_by_doc_id": len(set(splits)) == len(splits),
    }


def main() -> int:
    raw_dir = HERE / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    bodies: dict[str, bytes] = {}
    splits: dict[str, str] = {}
    for doc_id, meta in GUTENBERG_SOURCES.items():
        path = raw_dir / f"{doc_id}.txt"
        if path.exists() and path.stat().st_size > 0:
            raw = path.read_bytes()
            origin = "cached"
        else:
            raw = fetch_one(doc_id, meta["url"])
            path.write_bytes(raw)
            origin = "fetched"
        body = extract_gutenberg_body(raw)
        bodies[doc_id] = body
        splits[doc_id] = meta["split"]
        records.append({
            "id": doc_id,
            "url": meta["url"],
            "split": meta["split"],
            "origin": origin,
            "raw_bytes": len(raw),
            "body_bytes": len(body),
            "raw_sha256": sha256_hex(raw),
            "body_sha256": sha256_hex(body),
        })
        print(f"{doc_id:32s} {meta['split']:10s} raw={len(raw):8d} body={len(body):8d} "
              f"sha={records[-1]['body_sha256'][:12]} ({origin})")
    report = integrity_report(bodies, splits)
    manifest = {
        "experiment": "aether-micro-002",
        "license_note": LICENSE_NOTE,
        "sources": records,
        "integrity": report,
        "split_totals_bytes": {
            s: sum(r["body_bytes"] for r in records if r["split"] == s)
            for s in ("train", "validation", "test")
        },
    }
    out = HERE / "data" / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest -> {out}")
    print(f"exact duplicates: {report['exact_duplicate_groups']}")
    print(f"cross-split near duplicates (>= {NEAR_DUP_THRESHOLD}): "
          f"{report['cross_split_near_duplicates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
