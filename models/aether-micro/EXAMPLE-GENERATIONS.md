# Example generations (verbatim, poor generations preserved)

Generated 2026-12-08 from seed-0 `best.pt` checkpoints by `src/evaluate.py` (200 new bytes each; full outputs in `results/evaluation.json`, field `runs[].generations`). This is honest weak-model output at a ~1M-byte budget — loops and fragments are the finding, not a defect of the harness. Generation is from learned weights only (no retrieval, no external model).

## M1 AETHER-Micro (150,400 params)

Prompt: `Alice was beginning to get very tired`
- Greedy: ` the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the`
- Sampled (T=0.8, seed 0): ` sor anot ffrithe wat an hing.� I alstes astextrel, he so whe hand agrnetry thes at te and beden�··�I bet had of and a…`

Prompt: `The man said to the woman,`
- Greedy: ` and the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the`
- Sampled (T=0.8, seed 0): ` I douly tish which the of hat  how alstes astextrel, he so whe hand agrnetry thes at te and beden�··�I bet had of and…`

Prompt: `Once upon a time there was a`
- Greedy: `nd the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t`
- Sampled (T=0.8, seed 0): `s spouly tish which the of hat  how alstes astextrel, he so whe hand agrnetry thes at te and beden�··�I bet had of and…`

Prompt: `It was a bright cold day in April, and the clocks were striking`
- Greedy: ` the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the`
- Sampled (T=0.8, seed 0): ` sor ano ther which the of hat  how alstes astextrel, he so whe hand agrnetry thes at te and beden�··�I bet had of and…`

Note the sampled outputs across prompts share long identical spans — the model falls into a strong attractor sequence ("…alstes astextrel, he so whe hand agrnetry thes at te and beden…"). Word-like fragments ("the", "hand", "which", "sor") show local byte statistics are learned; grammar/continuation coherence is not, at this budget.

## M0 GRU baseline (263,936 params)

Prompt: `Alice was beginning` (greedy, from CLI verification run)
- Greedy: ` te te te te te te te te te te te te te te te te te te te te`
Full M0 generations for all four fixed prompts are in `results/evaluation.json` (run `m0_seed0`).

## Verified determinism
Greedy and seeded-sampled (T=0.8, seed 7) generation from `m1_seed0/best.pt` reproduced byte-for-byte across fresh processes (stdout comparison); different seeds produce different text. Empty prompt falls back to a single space byte (documented in `src/infer.py`).
