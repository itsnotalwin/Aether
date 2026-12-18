# models/aether-micro-004/data — corpus cache and provenance

Purpose: licensed natural-language corpus (Project Gutenberg public-domain
fiction/short stories/nonfiction plus Simple English Wikipedia CC BY-SA 4.0
educational extracts), document-disjoint train/validation/test splits frozen
before training, and the full provenance manifest. Raw caches are local and
gitignored where the parent project ignores them; `manifest.json` is the
committed record (source URL, license, split, byte counts, SHA-256).

## Key files

- `manifest.json` — per-document provenance: `doc_id`, `source`, `url` /
  `api_url`, `title` (wiki), `split`, `license`, `raw_bytes`/`body_bytes`,
  `raw_sha256`/`body_sha256`, `cache_location`. Top-level notes record the
  Gutenberg and CC BY-SA licenses, the wiki split rule
  (`sha256(title) mod 10`: 0=validation, 1=test, else train), and the EOA
  byte (0x00) convention.
- `raw/` — downloaded texts (gitignored cache; re-fetched by
  `../scripts/fetch_data_m004.py` using the manifest URLs).
- Split assembly lives in `../src/common_m004.py` (`split_corpus_bytes`):
  validation/test are held-out documents only, never trained on.

## Make / test changes

To add a document: fetch it legally, record license/provenance in the
manifest, assign its split by the frozen rule, and re-verify byte hashes.
Never move validation/test documents into training after the freeze.
