"""One-time dataset fetch for AETHER-M001.

Downloads 8 public-domain Project Gutenberg texts to data/raw/<id>.txt
and writes data/manifest.json (URL, split, byte count, SHA-256 of the raw
download and of the extracted body). One-time network use; training,
evaluation and inference never touch the network.

Licensing: Project Gutenberg eBooks are distributed under the Project
Gutenberg License (public-domain-derived texts; see each file header and
https://www.gutenberg.org/policy/license.html). No paid data, no APIs.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import GUTENBERG_URLS, SPLIT_OF, extract_gutenberg_body, sha256_hex  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
USER_AGENT = "Mozilla/5.0 (AETHER-M001 data fetch; research)"


def fetch(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> int:
    raw_dir = HERE / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": []}
    for doc_id in sorted(GUTENBERG_URLS):
        url = GUTENBERG_URLS[doc_id]
        dest = raw_dir / f"{doc_id}.txt"
        if dest.exists() and dest.stat().st_size > 0:
            raw = dest.read_bytes()
            status = "cached"
        else:
            raw = fetch(url)
            dest.write_bytes(raw)
            status = "downloaded"
        body = extract_gutenberg_body(raw)
        entry = {
            "id": doc_id, "url": url, "split": SPLIT_OF[doc_id],
            "status": status,
            "raw_bytes": len(raw), "raw_sha256": sha256_hex(raw),
            "body_bytes": len(body), "body_sha256": sha256_hex(body),
            "license": "Project Gutenberg License (public-domain-derived text)",
        }
        manifest["sources"].append(entry)
        print(f"{doc_id}: {status} raw={len(raw)} body={len(body)} sha256={entry['raw_sha256'][:16]}...")
    manifest_path = HERE / "data" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
