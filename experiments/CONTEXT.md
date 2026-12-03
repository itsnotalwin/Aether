# Experiments context
The executable aether.py is an exploratory PyTorch pilot with on-demand data generation, shared GRU encoder and MLP/tied/fixed/random/learned controls. protocol.md specifies limitations and the next confirmatory experiment. Run the smoke command in README, then inspect JSON and route counts. Output directories hold local checkpoints and results, not source; do not commit weights or claim superiority from pilot accuracy.

`learnability.py` imports the unchanged R1.E0 model and checks labels, overfit, and recall/state/parity learning curves. See `R1.E1.md` for the 90-run result and reproducibility commands. The near-matched tied comparison controls parameters only, not FLOPs; keep the exploratory status.

`ablation.py` adds same-width and near-matched encoder controls, route balancing and train-time dropout; reproduce R1.E2 with `--task parity` and `--task state` independently, specifying output files. `R1.E2.md` records per-seed primary counts and aggregate findings; raw JSON supplied separately to owner. See protocol.md for R1.E3 and publication gates.
