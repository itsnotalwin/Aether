# AETHER — project state
## Purpose
Investigate elastic, packet-recurrent neural computation under resource constraints; eventual static browser delivery and optional consenting peer execution.

## Architecture
Research: [research/CONTEXT.md](research/CONTEXT.md). Design: [architecture/CONTEXT.md](architecture/CONTEXT.md). PyTorch pilot: [experiments/CONTEXT.md](experiments/CONTEXT.md). Online execution: [training/CONTEXT.md](training/CONTEXT.md).

## Run / test
See README. CPU first; no downloads of training corpora. The pilot is a smoke-testable scaffold, not a benchmark suite.

## Current state
2026-12-04: research draft extracted from owner-supplied report; R1 pilot source prepared. Full budget-matched experiments, graph tasks, RIM/GNN/transformer baselines, deterministic resume, adaptive halting, low-bit training, browser runtime, networking and dashboard are not implemented. No validated advantage.

## Decisions and constraints
FP32 and local backpropagation first. Route identities and placement separate. Zero paid compute target. AETHER-0 specification is provisional. Do not infer that small packed weights equal training memory.

## Next action
Verify pilot source and run smoke tests, then preregister matched budget sweeps and held-out tasks before drawing conclusions.
