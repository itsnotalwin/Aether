# M005 data provenance

Natural-language data is the frozen M004 corpus, carried forward unchanged:

- `data/manifest.json` is byte-identical to
  `models/aether-micro-004/data/manifest.json` (verified by SHA-256 in the
  contract tests). Per-document SHA-256, `body_bytes`, source, and licence
  fields in the manifest are the provenance record.
- 305 train documents (17 Project Gutenberg public-domain editions + 288
  Simple Wikipedia extracts, CC BY-SA 4.0), 40 validation, 40 test —
  document-disjoint splits frozen in M004, reused (not re-drawn) so M005
  continuations are comparable to M004.
- Raw caches resolve M005 `data/raw/` -> M004 `data/raw/` -> M003 -> M002;
  training streams locally with bounded memory; no network access in any
  training path.
- Procedural training/evaluation data is generated dynamically by
  `src/procedural_m005.py` / `src/procedural_m003_frozen.py` from seeded
  RNGs (no permanent datasets, no external candidates).
