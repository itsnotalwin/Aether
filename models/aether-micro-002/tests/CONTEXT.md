# tests — CONTEXT

AETHER-M002 regression tests (unittest, CPU, offline). Run: `py -3 -m unittest discover -s tests -v` from `models/aether-micro-002/`.

- `test_models.py` — parameter budgets/matching (±5%), output shapes, causality (future-byte invariance) for every architecture, micro2 receptive-field connectivity.
- `test_stream_data.py` — document-boundary safety, cursor save/restore determinism, shuffle-capacity bound, fixture determinism, provenance records.
- `test_checkpoints.py` — atomic write, weights-only export loads with `weights_only=True` and contains no optimizer state, training-checkpoint identity validation, end-to-end resume equivalence through the training CLI on fixture data.
- `test_context_eval.py` — copy-probe fixture structure and score plumbing on a tiny model, context-sweep target identity across limits.
