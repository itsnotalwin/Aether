# AETHER-X003 — tests context

Phase A regression suite for the X003 protocol layer.

- `test_protocol3.py` — bidirectional byte accounting (both framing
  prefixes), actual-dtype storage accounting, frame-size limits, counter
  validation, the shared `REASONS` table, in-process codec round trips,
  and **malformed packets sent through the actual `worker3.py` subprocess**:
  each bad frame must draw a well-formed FAIL reply with the correct
  machine-readable reason, after which the same worker process serves a
  valid request (controlled rejection + continued availability). An
  over-limit declared frame draws `frame_too_large` and a clean exit 2.

Run: `py -3 -m unittest discover -s tests -v` from `experiments/aether-x003/`.
Worker tests load the preserved X002 checkpoint
`../aether-x002/results/checkpoints/perm32_seed0.npz` (read-only).
