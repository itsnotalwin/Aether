# M005 package/

Portable owner-facing inference assets (source copies; the built package
lands in `../package-out/`, git-ignored, weights private).

- `aether_infer.py` — offline CLI: `--mode continue` (text continuation),
  `--mode qa` (structured Q&A, stops at learned EOA byte 0x00), REPL with
  `:continue` / `:qa` / `:quit`, `--info` metadata dump. Loads weights with
  `weights_only=True`; generation is pure learned-weight greedy decoding —
  the interface never parses, looks up, or substitutes answers.
- `models.py` is copied next to the CLI at packaging time (builder +
  `HybridLM`); keep the package copy in sync with `../src/models.py`.
- `app.html` + `server.py` — stdlib-only local browser interface
  (127.0.0.1, POST /api/generate) backed by the same greedy generation;
  `generate_qa`/`generate_continue` in `aether_infer.py` are its backend.
  Copied into package-out/ at packaging time.

Every generated answer comes from the actual trained weights; interface
text printed around model output is framing only (see MODEL_CARD.md in the
built package).
