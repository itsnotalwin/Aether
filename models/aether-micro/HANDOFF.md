# HANDOFF — AETHER-M001 first trainable language model

Status: **complete engineering deliverable** on branch `research/aether-micro-001` (base `13603cf0060ddbddb2d2aea25d509b3d68ab71ea`, Stage D). Code, frozen config, data manifest, raw metrics evidence, evaluation, and this handoff are committed; trained weights are local (see below). No existing PRs merged; a separate PR from this branch is opened for review.

## What you have

Two byte-level LMs trained from scratch on public-domain text (Gutenberg), ~1M processed bytes each, 3 seeds:

| | M0 GRU baseline | M1 AETHER-Micro |
|---|---:|---:|
| params | 263,936 | 150,400 |
| val BPB (mean ± sd over seeds 0–2) | 4.04 ± 0.10 | 3.08 ± 0.01 |
| test BPB (Frankenstein, held out) | 3.97 ± 0.09 | 3.21 ± 0.01 |
| checkpoint | 3.19 MB | 1.84 MB |
| vs unigram (test 4.47) / bigram (test 3.54) | beats unigram, ~bigram level | beats both |

M1 (modular, fixed composition — no router, no PRRT) beat M0 on every seed with 43% fewer parameters at this budget. That is a result about this protocol, not a general superiority claim: M1 sees only 9 bytes of context (causal conv; no attention/recurrence) and parameter counts are not matched (M1 = 57% of M0). Full honest analysis: `report/EVALUATION.md`. Generation quality is poor (loops/fragments) at 1M bytes — expected, preserved verbatim in `EXAMPLE-GENERATIONS.md`. §8 criteria are met: end-to-end training, beyond-unigram learning, finite held-out loss, generation from learned weights, save/load/resume (all test-verified).

## Run it (offline, no internet after first fetch)

```sh
cd models/aether-micro
py -3 src/fetch_data.py            # one-time: downloads 8 Gutenberg texts to data/raw/
py -3 src/infer.py --checkpoint results/runs/m1_seed0/best.pt --info
py -3 src/infer.py --checkpoint results/runs/m1_seed0/best.pt --prompt "Alice was beginning" --max-new 200 --temperature 0.8
py -3 src/infer.py --checkpoint results/runs/m1_seed0/best.pt --prompt "Alice was beginning" --greedy
```
On this Windows machine use `py -3` (bare `python` is the Store stub). `--info` prints architecture/params/step/metrics. Temperature, length, and greedy/seeded sampling are reproducible across fresh processes (verified).

## Where the weights are

`results/runs/m{0,1}_seed{0,1,2}/best.pt` (+ `last.pt`, `metrics.jsonl`, `summary.json`) exist **locally on this machine** and are gitignored by design — weights are never published without owner approval. Integrity: SHA-256 of every checkpoint in `results/checkpoint-hashes.json` (committed). If a checkpoint file is lost, retrain with the commands below; same seeds/data reproduce equivalent runs (CPU nondeterminism across thread counts may cause small numeric drift — hashes cover the committed-run artifacts exactly).

## Reproduce the experiment

```sh
py -3 src/fetch_data.py
py -3 src/train.py --arch gru   --seed 0 --train-bytes 1000000 --out results/runs/m0_seed0
py -3 src/train.py --arch micro --seed 0 --train-bytes 1000000 --out results/runs/m1_seed0   # seeds 1,2 likewise
py -3 src/evaluate.py --runs results/runs/m0_seed0 results/runs/m1_seed0 --out results/evaluation.json
py -3 -m unittest discover -s tests -v    # 20 tests: budgets, causality, resume, save/load
```
Resume: add `--resume results/runs/m1_seed0/last.pt` (same `--train-bytes` budget; schedule preserved). Frozen protocol: `config.json`. Data provenance/splits/hashes: `data/manifest.json`.

## Key files

- `ARCHITECTURE.md` — M0/M1 spec, param tables, causality limits, init fix rationale.
- `config.json` — frozen experimental configuration (don't edit silently; new budget = new config).
- `src/models.py` · `src/data.py` · `src/baselines.py` · `src/train.py` · `src/infer.py` · `src/evaluate.py` · `src/fetch_data.py`
- `report/EVALUATION.md` · `MODEL-CARD.md` · `EXAMPLE-GENERATIONS.md` · `CONTEXT.md`
- `results/evaluation.json` · `results/evidence/*.metrics.jsonl` · `results/checkpoint-hashes.json`

## Cautions / next steps (not done here, per assignment §9)

- Checkpoint loading uses pickle (`weights_only=False`): only load checkpoints you produced/trust.
- Do not increase the byte budget, add seeds, or start frozen-module/distributed/browser work without a new frozen config and owner approval.
- Natural follow-ups for a future frozen config: width-matched M1 variant, longer-context mechanism for M1, larger budget, module-replacement probes on the frozen backbone.
- Governance: no novelty/efficiency claims beyond `report/EVALUATION.md`; preserve negative results; existing research branches/PRs untouched.
