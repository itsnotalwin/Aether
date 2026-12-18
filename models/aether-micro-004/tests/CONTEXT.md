# models/aether-micro-004/tests — contract tests

Purpose: fast, deterministic checks that the frozen M004 protocol is intact
before any training/evaluation numbers are trusted.

## Key files

- `test_m004_contracts.py` — architecture/param-count (333,312), config
  identity hash, parent checkpoint hash verification, curriculum stage
  boundaries, EOA span arithmetic, eval-seed floors (selection
  9,000,001 / test 8,000,001), milestone byte accounting
  (step × 4096), and checkpoint `weights_only=True` round-trips.

## Make / test changes

    py -3 -m unittest discover -s tests -v

Run from `models/aether-micro-004/`. Tests must stay offline and fast
(no training loops); heavy checks belong in `../scripts/`.
