# tests — CONTEXT

Unittest suite for AETHER-M001. Run from `models/aether-micro/`:
`py -3 -m unittest discover -s tests -v`

- `test_models.py` — parameter budgets (M0=263,936 / M1=150,400 at d=128; both in 100k–500k), forward shapes, M1 causal-masking (future bytes cannot change past logits), tied-head check.
- `test_data.py` — Gutenberg body extraction, split disjointness, sampler determinism (same seed → same windows; resume state round-trip), fixture corpus determinism.
- `test_training.py` — tiny-fixture overfit (loss drops on fixed batch), save/load deterministic-generation reproduce in a fresh model instance, resume-equivalence (resumed run matches uninterrupted run on fixture), non-finite detection helper path.
- `test_baselines.py` — unigram/bigram fit + evaluate sanity on fixture (bigram beats unigram on structured data; finite losses).

All tests are offline (fixture bytes only, no downloads). Training tests use small configs via `--fixture` and tiny budgets so the suite stays fast on CPU.
