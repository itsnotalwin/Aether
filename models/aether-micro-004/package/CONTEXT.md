# models/aether-micro-004/package — owner-facing inference source

Purpose: the portable offline-inference CLI shipped in the owner package.
`package_m004.py` copies this file verbatim into the gitignored
`package-out/` next to the selected weights, `models.py`, model card and
SHA-256 manifest. Trained weights are never committed here.

## Key files

- `aether_infer.py` — `continue` mode (fixed-length text continuation) and
  experimental `qa` mode (structured formats only: K:/Q:, [key=, <key> =>,
  remember/recall, COPY, short-passage questions; stops at the learned EOA
  byte 0x00 or a safety cap). Greedy decoding only; verbatim model bytes;
  no database, no external model, no symbolic answers. Interactive REPL
  via `--interactive`.

## Make / test changes

Keep examples limited to trained formats (see `../src/procedural_m003_frozen.py`
templates) and never imply open-domain QA. Test offline after packaging:
`python aether_infer.py --weights aether-m004.weights.pt --mode continue --prompt "..."`
and `--mode qa` with a trained-format prompt; verify against
`package-out/SHA256SUMS`.
