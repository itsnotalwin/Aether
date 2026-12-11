import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_data import extract_gutenberg_body, local_document_stream, sha256_hex

HERE = Path(__file__).resolve().parent.parent
man = json.loads((HERE / "data" / "manifest.json").read_text(encoding="utf-8"))
ok = True
for r in man["sources"]:
    got = b"".join(local_document_stream(r["id"], HERE / "data" / "raw"))
    ref = extract_gutenberg_body((HERE / "data" / "raw" / (r["id"] + ".txt")).read_bytes())
    same = (got == ref) and (sha256_hex(got) == r["body_sha256"])
    print(r["id"], "len", len(got), "==ref", got == ref, "sha-ok", sha256_hex(got) == r["body_sha256"])
    ok = ok and same
print("ALL STREAM==CACHED:", ok)
sys.exit(0 if ok else 1)
