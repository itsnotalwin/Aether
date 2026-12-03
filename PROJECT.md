# AETHER — project state
## Purpose
Investigate elastic, packet-recurrent neural computation under resource constraints; eventual static browser delivery and optional consenting peer execution.

## Architecture
Research: [research/CONTEXT.md](research/CONTEXT.md). Design: [architecture/CONTEXT.md](architecture/CONTEXT.md). PyTorch pilot: [experiments/CONTEXT.md](experiments/CONTEXT.md). Online execution: [training/CONTEXT.md](training/CONTEXT.md).

## Run / test
See README. CPU first; no downloads of training corpora. The pilot is a smoke-testable scaffold, not a benchmark suite.

## Current state
2026-12-04: research draft extracted from owner-supplied report; R1 pilot source prepared. Five-variant CPU smoke and 25-run five-seed pilot completed; all models near chance. See [R1.E0.v1](experiments/R1.E0.v1.md). Full budget-matched experiments, graph tasks, RIM/GNN/transformer baselines, deterministic resume, adaptive halting, low-bit training, browser runtime, networking and dashboard are not implemented. No validated advantage.

## Decisions and constraints
FP32 and local backpropagation first. Route identities and placement separate. Zero paid compute target. AETHER-0 specification is provisional. Do not infer that small packed weights equal training memory.

## Next action
Validate label generation and tiny-batch overfit; build a simpler finite-state curriculum and learning curves; then freeze matched budgets and held-out tasks. Preserve the negative pilot.
