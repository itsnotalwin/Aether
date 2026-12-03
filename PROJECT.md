# AETHER — project state
## Purpose
Investigate elastic, packet-recurrent neural computation under resource constraints; eventual static browser delivery and optional consenting peer execution.

## Architecture
Research: [research/CONTEXT.md](research/CONTEXT.md). Design: [architecture/CONTEXT.md](architecture/CONTEXT.md). PyTorch pilot: [experiments/CONTEXT.md](experiments/CONTEXT.md). Online execution: [training/CONTEXT.md](training/CONTEXT.md).

## Run / test
See README. CPU first; no downloads of training corpora. The pilot is a smoke-testable scaffold, not a benchmark suite.

## Current state
2026-12-04: research draft extracted from owner-supplied report; R1 pilot source prepared. Five-variant CPU smoke and 25-run five-seed pilot completed; all models near chance. See [R1.E0.v1](experiments/R1.E0.v1.md). R1.E1 diagnostic completed: 90 runs, 2560 checked labels, tiny-batch overfit passed; learned routing reaches 98.40% recall, 100% state and 70.27% parity at length 16, versus matched tied GRU 100%, 100%, 84.96%. See [R1.E1](experiments/R1.E1.md). R1.E2: 70 fresh runs, 185 cumulative exploratory runs. Near-matched encoder reaches 100% length-32 parity versus learned router 61.88%; dropout-trained routing restores 100% masked state accuracy versus 87.34% plain routing, but random routing also reaches 100%. See [R1.E2](experiments/R1.E2.md). Full budget-matched experiments, graph tasks, RIM/GNN/transformer baselines, deterministic resume, adaptive halting, low-bit training, browser runtime, networking and dashboard are not implemented. No validated advantage.

## Decisions and constraints
FP32 and local backpropagation first. Route identities and placement separate. Zero paid compute target. AETHER-0 specification is provisional. Do not infer that small packed weights equal training memory.

## Next action
R1.E3: remove the recurrent encoder confound by placing routed modules in per-symbol transitions. Add plain recurrent, matched tied, random/fixed, and RIM-like controls, stronger compositional tasks and resource accounting. Freeze confirmatory protocol before final runs. Working paper draft v0.1 prepared for owner review outside the public repository; not submission-ready. See experiments/protocol.md for publication gates.
