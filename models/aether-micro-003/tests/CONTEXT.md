# tests — CONTEXT

Offline CPU unittest suite (46 tests): py -3 -m unittest discover -s tests -v

- test_models.py — exact parameter counts/matching, output shapes, causality,
  corrected 127-vs-128 receptive-field reach, attention full reach, MACs.
- test_procedural.py — window length/shift, copy property, variable answer
  positions, competing identifiers, template/vocabulary disjointness,
  counterfactual pairs, disjoint train/eval content, resume determinism,
  answer-span weighting.
- test_stream_data.py — streaming boundaries, cursor resume, frozen split
  disjointness, fresh-test enforcement, manifest hashes/portable paths.
- test_checkpoints.py — weights-only safety + identity, identity validation,
  end-to-end exact resume under the mixed condition.
- test_eval_corrections.py — strict UTF-8 validity, bounded repeat-window
  search, autoregressive-vs-teacher-forced distinction, run identity audit
  (including "files exist but empty metrics" rejection), path scrubbing.
- test_inference.py — offline weights-only load, deterministic generation,
  metadata identity, CLI info.

Tests use tests/_tmp (gitignored) for artifacts and never touch M001/M002.
