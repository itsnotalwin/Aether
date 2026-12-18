"""One-time M003 corpus fetch into local caches + committed manifest.

New M003 documents are downloaded to data/raw/<id>.txt (gitignored). The 13
M002 documents are reused from the sibling milestone cache
(../aether-micro-002/data/raw) rather than duplicated. The committed
data/manifest.json records provenance, licenses, per-document SHA-256, cache
location (repo-relative), split totals, unique source bytes, and integrity
checks (exact duplicates across all documents; cross-split near duplicates).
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
    M003_DIR,
    M003_SPLITS,
    _USER_AGENT,
    cache_location,
    extract_gutenberg_body,
    resolve_document_path,
    sha256_hex,
)

HERE = M003_DIR
NEAR_DUP_BLOCK = 2048
NEAR_DUP_THRESHOLD = 0.5


def fetch_one(doc_id: str, url: str, timeout_s: float = 180.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        return resp.read()


def block_fingerprint(data: bytes, block: int = NEAR_DUP_BLOCK) -> set[str]:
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


def split_of(doc_id: str) -> str:
    for split in ("train", "validation", "test", "historical_test"):
        if doc_id in M003_SPLITS.get(split, ()):
            return split
    raise KeyError(doc_id)


def integrity_report(bodies: dict[str, bytes], splits: dict[str, str]) -> dict:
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
            if splits[a] == splits[b]:
                continue
            sim = jaccard(fps[a], fps[b])
            if sim >= NEAR_DUP_THRESHOLD:
                near.append({"docs": [a, b], "splits": [splits[a], splits[b]],
                             "block_jaccard": sim})
    return {
        "exact_duplicate_groups": exact_dups,
        "cross_split_near_duplicates": near,
        "near_dup_method": ("2KB-block SHA-256 fingerprint Jaccard, threshold "
                            f"{NEAR_DUP_THRESHOLD}"),
        "split_disjoint_by_doc_id": (
            set(M003_SPLITS["train"]).isdisjoint(M003_SPLITS["validation"])
            and set(M003_SPLITS["train"]).isdisjoint(M003_SPLITS["test"])
            and set(M003_SPLITS["validation"]).isdisjoint(M003_SPLITS["test"])),
    }


def main() -> int:
    raw_dir = HERE / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    bodies: dict[str, bytes] = {}
    splits: dict[str, str] = {}
    for doc_id in sorted(GUTENBERG_SOURCES):
        meta = GUTENBERG_SOURCES[doc_id]
        split = split_of(doc_id)
        path = resolve_document_path(doc_id, raw_dir)
        if path.exists() and path.stat().st_size > 0:
            raw = path.read_bytes()
            origin = "cached" if path.parent == raw_dir else "cached_legacy"
        else:
            raw = fetch_one(doc_id, meta["url"])
            path.write_bytes(raw)
            origin = "fetched"
        body = extract_gutenberg_body(raw)
        bodies[doc_id] = body
        splits[doc_id] = split
        records.append({
            "id": doc_id,
            "url": meta["url"],
            "split": split,
            "origin": origin,
            "cache_path": cache_location(doc_id, raw_dir),
            "raw_bytes": len(raw),
            "body_bytes": len(body),
            "unique_body_bytes": len(body),
            "raw_sha256": sha256_hex(raw),
            "body_sha256": sha256_hex(body),
        })
        print(f"{doc_id:34s} {split:14s} raw={len(raw):8d} body={len(body):8d} "
              f"sha={records[-1]['body_sha256'][:12]} ({origin})")
    report = integrity_report(bodies, splits)
    totals = {s: sum(r["body_bytes"] for r in records if r["split"] == s)
              for s in ("train", "validation", "test", "historical_test")}
    manifest = {
        "experiment": "aether-micro-003",
        "license_note": LICENSE_NOTE,
        "split_rule": ("Document-disjoint. Train: 12 public-domain books. "
                       "Validation: Dracula + Great Expectations (M002 selection "
                       "documents; disjoint from train). Test: Huckleberry Finn + "
                       "Middlemarch, never examined in M001/M002. M002 test books "
                       "Moby-Dick + The Odyssey are historical development "
                       "evidence only and are not the M003 test set."),
        "sources": records,
        "integrity": report,
        "unique_source_bytes": totals,
        "split_totals_bytes": totals,
        "total_unique_source_bytes": sum(totals.values()),
    }
    out = HERE / "data" / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest -> {out}")
    print(f"totals: {totals}")
    print(f"exact duplicates: {report['exact_duplicate_groups']}")
    print(f"cross-split near duplicates: {report['cross_split_near_duplicates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
