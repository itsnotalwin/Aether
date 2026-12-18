# models/aether-micro — CONTEXT

AETHER-M001: first trainable byte-level language models (M0 GRU baseline, M1 AETHER-Micro modular candidate), trained from scratch on public-domain text. Branch `research/aether-micro-001`, base `13603cf` (Stage D).

## Key files
- `config.json` — frozen experimental configuration (read-only after freezing; new budget = new config file).
- `ARCHITECTURE.md` — model specification (M0/M1, param counts, fixed module composition, what's excluded and why).
- `src/models.py` — M0 GRU + M1 AETHER-Micro (shared byte embedding, pre-LN residual blocks, fixed uniform module combining, tied head for M1). No router.
- `src/data.py` — streaming byte-window loader (bounded memory), seeded window sampling, Gutenberg body extraction, document-level splits, SHA-256 manifest.
- `src/baselines.py` — empirical unigram + smoothed bigram models (fit on train split only).
- `src/train.py` — training CLI: AdamW, cosine schedule, grad clip, non-finite detection, checkpoint save/resume, validation eval, JSONL metrics.
- `src/evaluate.py` — held-out bits-per-byte / accuracy, resource timing, fixed-prompt generation dump. Imports `src/infer.py` generation logic so eval and CLI cannot drift.
- `src/infer.py` — offline CLI inference (load checkpoint, prompt, temperature/length, deterministic greedy mode).
- `src/fetch_data.py` — one-time dataset download script (writes `data/raw/<id>.txt` + manifest hashes). Training itself is offline.
- `tests/` — unittest suite (param-count budget, causal masking, overfit tiny fixture, save/load deterministic reproduce, resume equivalence, streaming batch shapes, baseline sanity).
- `data/` — downloaded public-domain texts + manifest (gitignored raw bytes are re-fetchable; manifest with hashes committed). `data/fixture/` — deterministic offline fixture for tests.
- `results/` — raw training JSONL, evaluation JSON, generations, checkpoint hashes (committed evidence). Trained `.pt` weights under `results/runs/<run>/` are gitignored local artifacts, kept for the owner and not published without approval (see HANDOFF); their SHA-256 hashes are committed in `results/checkpoint-hashes.json`.
- `report/EVALUATION.md`, `MODEL-CARD.md`, `HANDOFF.md` — results narrative, model card, reproduction handoff.

## How to run
```sh
py -3 src/fetch_data.py
py -3 src/train.py --arch gru --seed 0 --train-bytes 1000000 --out results/runs/m0_seed0
py -3 src/train.py --arch micro --seed 0 --train-bytes 1000000 --out results/runs/m1_seed0
py -3 src/evaluate.py --runs results/runs/m0_seed0 results/runs/m1_seed0 --out results/evaluation.json
py -3 src/infer.py --checkpoint results/runs/m1_seed0/best.pt --prompt "Alice was beginning"
py -3 -m unittest discover -s tests -v
```
Use `py -3` on Windows (bare `python` is the Microsoft Store stub on this machine). CPU-only; no network needed after fetch; no external APIs anywhere.

## Dependencies / interfaces
PyTorch CPU + stdlib only. Checkpoint format: `torch.save` dict with `arch`, `config`, `state_dict`, `step`, `train_bytes`, `rng_state`, `metrics`; loaded with `weights_only=False` (trusted-local only, same warning as root README). CLI infer and evaluate share `models.build_model` + `infer.generate_bytes`.
