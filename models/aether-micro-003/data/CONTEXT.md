# data — CONTEXT

Frozen M003 corpus provenance and integrity.

- manifest.json — committed record of all 18 public-domain Project Gutenberg
  documents: id, URL, split, origin (fetched/cached/cached_legacy), portable
  cache path, raw and body byte counts, SHA-256 hashes, split totals, unique
  source bytes, and integrity checks (exact duplicates, cross-split near
  duplicates, split disjointness).
- raw/ — gitignored local cache of the 5 NEW M003 documents (Emma, Jane Eyre,
  The Brothers Karamazov, Huckleberry Finn, Middlemarch). The 13 M002 documents
  are reused from ../aether-micro-002/data/raw to avoid duplication.

Splits (frozen): train 12 books (7,881,380 body bytes); validation Dracula +
Great Expectations (selection only); test Huckleberry Finn + Middlemarch
(never examined in M001/M002); historical_test Moby-Dick + Odyssey (M002 test
books, development evidence only).

Rebuild: py -3 src/fetch_manifest.py (one-time network fetch for missing
documents, then offline). Do not edit split assignments after freeze.
