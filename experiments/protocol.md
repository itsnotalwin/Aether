# R1 pilot protocol — exploratory, not preregistered confirmation
## Question
Can learned module selection provide useful computation beyond fixed/random routes and ordinary tied recurrence?

## Pilot
Two exact-label tasks: sum mod 11 and alternating sum mod 11. Generate sequences online; train lengths 4–8, evaluate length 8 and extrapolation length 12 using separate deterministic generator seeds. Samples may coincide by chance; this is not a disjoint exhaustive test. Chance accuracy for uniform labels is about 9.1%. MLP here is a shared GRU encoder plus an MLP core, not a pure MLP baseline.

Controls: tied GRUCell, round-robin pool, random pool, learned top-1 pool. Compare 0% versus 25% sampled per-example module dropout; this is not yet physical host failure. Fixed hop count. Log parameter count, examples, training wall time, last loss, accuracy and route counts. Checkpoints are saved at completion only and resume is not implemented. Do not treat arbitrary .pt files as safe.

## Confirmatory design — must be frozen before results
Add graph and finite-state tasks, pure MLP, plain GRU, small transformer, tied transformer, message-passing GNN and RIM-like baseline. Use five or more seeds, separate tune/test seeds, matched parameter and measured train/inference FLOP comparisons as independent sweeps. Include chance and simple exact algorithm references. Count router/encoder and dense expert training. Report peak RAM, latency, route collapse, per-task specialization, uncertainty, dropout curves, and accuracy versus compute and bytes. Include learned halting and low-bit variants only in separate ablations.

Proposed decision gate from report (not approved): match strongest baseline using <=50% deployed parameters or <=70% inference FLOPs, or improve OOD accuracy >=20% relative at equal budget; also lose <10 absolute percentage points under 25% random module removal. Define matching tolerance, uncertainty and thresholds before confirmatory runs. Revisit if all methods remain near chance; no claim from a tiny smoke run.
