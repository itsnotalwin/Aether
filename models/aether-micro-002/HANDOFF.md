# HANDOFF — AETHER-M002 longer-context language models

Status: **complete** on branch `research/aether-micro-002` (base
`a8c62f29e3ffeee2a13e6c8671c4f80e715001b5`, AETHER-M001). Frozen protocol: `config.json`.
Full analysis: `report/EVALUATION.md`. Model card: `MODEL-CARD.md`. Verbatim generations:
`EXAMPLE-GENERATIONS.md`. No existing PRs merged; a separate PR from this branch is opened.

## Headline results (fresh test: Moby-Dick + Odyssey, bits/byte)

| model | params | 1M | 5M | best (≤10M) |
|---|---:|---:|---:|---:|
| micro2 (candidate) | 334,848 | 3.072±0.049 | 2.660±0.041 | 2.580±0.014 |
| conv_pm (serial conv control) | 336,384 | 2.964±0.058 | 2.636±0.036 | **2.534±0.016** |
| gru_pm (GRU control) | 335,156 | 3.392±0.063 | 2.803±0.016 | 2.749±0.017 |
| transformer_pm (control) | 335,040 | 3.502±0.029 | 2.741±0.035 | 2.627±0.016 |
| micro1 (M001 arch, fresh 1M) | 150,400 | 3.387±0.037 (best) | — | — |
| gru1 (M001 arch, fresh 1M) | 263,936 | 4.101±0.026 (best) | — | — |

Baselines (test): unigram 4.552 · bigram 3.569 · trigram 3.022 · interpolated 3.149.

Honest readings:

1. **M002 ≫ M001** at equal protocol/budget (joint effect of budget+context+data pool).
2. **micro2 does not beat conv_pm** — the serial control with identical dilations wins every
   paired seed at 10M (2.534 vs 2.580). No evidence modular uniform composition helps here.
3. **Learned long-context use is minimal** for conv models (L9→L128 BPB flat within ~0.005 bits;
   repeat-probe gains ≤0.024 bits) and small-but-real for the Transformer. **All models fail the
   synthetic copy probe (0% exact)** — theoretical RF=127 ≠ demonstrated use. This is M003's
   central open problem.
4. Greedy decoding loops badly (rep-trigram 0.71–0.99); sampled T=0.8 text is word-like but
   incoherent. Preserved verbatim, unfiltered.

## Run it (offline after first fetch)

```sh
cd models/aether-micro-002
py -3 src/fetch_manifest.py        # one-time: 13 Gutenberg texts -> data/raw/ + data/manifest.json
py -3 src/infer.py --checkpoint results/runs/micro2_seed0/best.weights.pt --info
py -3 src/infer.py --checkpoint results/runs/micro2_seed0/best.weights.pt --prompt "Alice was beginning" --temperature 0.8 --top-k 40
py -3 src/infer.py --checkpoint results/runs/micro2_seed0/best.weights.pt --interactive
py -3 -m unittest discover -s tests -v    # 20 tests
```

Windows: use `py -3`. Training streams from the local cache incrementally (`--prefer-cache`) or
live over HTTPS (omit the flag; `src/check_stream.py` verifies the live path byte-for-byte).
Full training checkpoints are trusted-local pickle; `*.weights.pt` exports load with
`weights_only=True` — prefer those for sharing/inference.

## Where the weights are

`results/runs/<arch>_seed<n>/` per run: `best.pt`/`last.pt` (training, resumable),
`best.weights.pt`/`last.weights.pt` (inference export), `milestone_<bytes>.pt/.weights.pt` at
1M/5M/10M, `metrics.jsonl`, `summary.json`, `run.json`. All `.pt` files are gitignored local
artifacts (owner approval required before any publication); SHA-256 for all 168 checkpoint files
is committed in `results/checkpoint-hashes.json`. Evidence copies of metrics/summaries:
`results/evidence/`.

## Reproduce the experiment

```sh
py -3 src/fetch_manifest.py
py -3 src/evaluate.py --runs results/runs/micro2_seed0 ... --out results/evaluation.json
# training (frozen matrix; ~65 min total on this machine):
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_matrix.ps1
# or single runs:
py -3 src/train.py --arch micro2 --seed 0 --prefer-cache --out results/runs/micro2_seed0
py -3 src/train.py --arch micro1 --seed 0 --prefer-cache --train-bytes 1000000 --milestones 1000000 --out results/runs/micro1_seed0
```

Resume exactly: add `--resume results/runs/<run>/last.pt` (identity-hash validated; RNG + stream
cursor + scheduler state restored; covered by an end-to-end test).

## Engineering notes (worth knowing)

- **Streaming normalization bug caught pre-freeze:** the first streaming draft stripped only
  markers, while cached/eval paths applied full body extraction — training would have seen raw
  license headers. Fixed to a byte-exact streaming equivalent of the reference normalization
  (verified identical on all 13 docs, incl. CRLF edge cases; literal rule: collapse runs of 3+
  bare `\n` bytes only, `\r` breaks runs). Lesson: always hash-compare stream vs cache.
- Atomic checkpoints (temp file + fsync + os.replace); config-identity SHA-256 gates resume;
  weights-only exports contain no optimizer/cursor state.
- Windows path length: the 6,000+ char PowerShell command line in error messages was a harness
  artifact; actual training used short relative paths.

## Cautions / next steps (not done here)

- Do not escalate beyond 10M bytes or retune per-arch without a new frozen config.
- M003 candidates: (a) longer training with induction/copy-oriented data pressure;
  (b) attention-conv hybrids given the Transformer's small real long-context gain;
  (c) frozen-backbone module replacement probes (micro2's stated motivation, still untested).
- Weights remain local/private; hashes committed. No merges performed by this work.
