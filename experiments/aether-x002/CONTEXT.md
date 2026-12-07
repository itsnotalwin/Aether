# AETHER-X002 — context

Neural interoperability through genuinely serialized packets: can independently trained
modules perform reliable long-chain computation when **only bytes** cross the boundary?
Successor to X001 (`../aether-x001/`), whose audit showed the v1 packet was never on the
compute path. X001 is preserved unchanged; X002 is additive on `research/aether-x-001`.

**Status:** COMPLETE 2026-12-08. All frozen gates passed: G0 23/23 protocol
tests; G1 256/256 transitions (discrete, all seeds); G2 same-codebook
replacements preserve performance, incompatible codebook abstains 256/256,
wrong-operation control correct. See `RESULTS.md` / `LIMITATIONS.md`.

## Layout
- `EXPERIMENT-PLAN.md` — frozen protocol, gates G0–G3, success criteria, budgets.
- `PROTOCOL.md` — binary packet v2 wire format and receiver rejection rules.
- `src/packet.py` — encode/decode/validate, payload codecs (fp32/int8/int4/discrete).
- `src/codebook.py` — codebooks with separated representation/weight RNG streams; full CRC-32 ids.
- `src/tasks2.py` — perm32 (X001 construction) + disjoint wrong-operation generator.
- `src/models2.py` — seeded per-op MLPs; `src/train2.py` — per-module local training.
- `src/worker.py` — separate-process module worker (bytes-only pipe boundary).
- `src/transitions.py` — exhaustive 256-transition + replacement evaluation.
- `src/chains.py` — long-chain evaluation through the process boundary.
- `tests/test_packet.py` — G0 regression suite (unittest; run: `py -3 -m unittest discover -s tests -v` from `experiments/aether-x002/`).
- `results/raw/`, `results/aggregated/` — raw JSON per run, aggregated tables.
- `RESULTS.md`, `LIMITATIONS.md`, `HANDOFF.md` — written after gates pass/fail as encountered.

## How to run
```sh
cd experiments/aether-x002
py -3 -m unittest discover -s tests -v          # G0 protocol gate
py -3 src/run_protocol_tests.py                  # writes results/protocol-tests.json
py -3 src/transitions.py                         # G1 exhaustive + G2 replacements
py -3 src/chains.py                              # G3 long chains (only if G1/G2 pass)
```

## Hard constraints
R0 only; CPU only; one thread; no downloads; no merging. The receiver reconstructs its input
exclusively from packet bytes + its declared codebook. Codebook/decoder costs are always
counted. All results, including failures and abstentions, are preserved.
