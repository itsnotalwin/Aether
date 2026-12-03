# AETHER — project state
## Purpose
Investigate elastic, packet-recurrent neural computation under resource constraints; eventual static browser delivery and optional consenting peer execution.

## Architecture
Research: [research/CONTEXT.md](research/CONTEXT.md). Design: [architecture/CONTEXT.md](architecture/CONTEXT.md). PyTorch pilot: [experiments/CONTEXT.md](experiments/CONTEXT.md). Online execution: [training/CONTEXT.md](training/CONTEXT.md).

## Run / test
See README. CPU first; no downloads of training corpora. The pilot is a smoke-testable scaffold, not a benchmark suite.

## Current state
2026-12-04: research draft extracted from owner-supplied report; R1 pilot source prepared. Five-variant CPU smoke and 25-run five-seed pilot completed; all models near chance. See [R1.E0.v1](experiments/R1.E0.v1.md). R1.E1 diagnostic completed: 90 runs, 2560 checked labels, tiny-batch overfit passed; learned routing reaches 98.40% recall, 100% state and 70.27% parity at length 16, versus matched tied GRU 100%, 100%, 84.96%. See [R1.E1](experiments/R1.E1.md). Full budget-matched experiments, graph tasks, RIM/GNN/transformer baselines, deterministic resume, adaptive halting, low-bit training, browser runtime, networking and dashboard are not implemented. No validated advantage.

## Decisions and constraints
FP32 and local backpropagation first. Route identities and placement separate. Zero paid compute target. AETHER-0 specification is provisional. Do not infer that small packed weights equal training memory.

## Next action
R1.E2: encoder-only baseline, reset-free/longer sequence stress tests and new held-out seeds; separately test router load balancing and dropout training. Freeze compute/parameter budgets before confirmatory runs. Preserve negative results.
