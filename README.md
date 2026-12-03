# AETHER
Experimental internet-native neural computation. Local-first, zero paid infrastructure target.

**Status:** R0 draft research and R1 exploratory pilot. No validated architecture advantage, no trained release and no hosted runtime yet.

- [Project state](PROJECT.md)
- [Draft foundational report](research/foundational-report-draft.md)
- [Research corrections](research/review.md)
- [Pilot design](architecture/aether-0.md)
- [Experiment protocol](experiments/protocol.md)
- [Free notebook instructions](training/online.md)

## Quick start
Install PyTorch in a Python environment, then run:

```sh
python -m pip install -r requirements.txt
python experiments/aether.py --steps 3 --width 16 --batch 8 --hops 2 --output ''
python experiments/aether.py --steps 100 --seeds 0 1 2 3 4 --output runs/pilot
```

The pilot trains on generated modular arithmetic and reports held-out length tests and routing counts. It is **not** a matched-budget scientific result. Checkpoints are trusted-local only; never load unknown pickle-based files.

## First experimental result
[R1.E0.v1](experiments/R1.E0.v1.md): 25 CPU training runs across five variants and five seeds. All near chance; no architectural benefit established. Next: validate learnability on easier tasks before scaling.

## R1.E1 learnability diagnostic
[Results](experiments/R1.E1.md) and [trainer](experiments/learnability.py). Run `python experiments/learnability.py` to reproduce exploratory CPU comparisons. 90 runs confirmed learnability but not superiority; a parameter-near-matched tied GRU leads on parity.
