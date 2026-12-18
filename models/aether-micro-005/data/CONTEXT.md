# M005 data/

- `manifest.json` — byte-identical to M004's frozen manifest (305 train /
  40 validation / 40 test documents, per-document SHA-256 +
  `body_bytes` + license). Natural text only reaches training via
  bounded-memory streaming over cached raw files (M005 `data/raw/` ->
  M004 `data/raw/` -> M003 -> M002 resolution); no network in training
  paths. Validation/test documents never enter training streams.
- `PROVENANCE.md` — source/licence record (M004 manifest carried forward;
  Simple Wikipedia CC BY-SA 4.0, public-domain Project Gutenberg editions).
- `raw/` — local cache (git-ignored); populated only by the M004/M003 fetch
  scripts. Procedural data is generated dynamically — no permanent datasets.
