# M005 tests/

Contract tests guarding the frozen protocol (offline, fast, no training
loops): architecture identity (333,312 params, config match), budget
arithmetic (8 x 5M = 40M, 1,220 steps, exact milestone bytes), parent hash
verification (live SHA-256 against `config.json`), paired-seed formulas,
factorial factors (ratio 0.15, weight 20, optimizer), manifest byte-identity
with M004 + split counts (305/40/40) + no-NUL eval corpora, diversified
held-out template exclusion, verbatim original windows, EOA round-trip and
counter semantics, batch-source resume, 16 frozen eval splits, seed floors
(7M/6M, 256 items), counterfactual same-length preservation, held-out
wording presence in json/table/dialogue/passage splits, LR warmup/cosine
shape, and weights-only checkpoint round-trips with identity guard.

Run: `py -3 -m unittest discover -s models/aether-micro-005/tests -v`
