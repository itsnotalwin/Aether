# R1.E4 source context

Self-contained corrected research code. `tasks.py` defines versioned procedural benchmarks; `reference.py` independently solves them. `models.py` implements routing, recurrent, RIM-inspired and SCRB controls. `runner.py` canonicalizes configurations and writes atomic schema-validated results. `resources.py` separates analytical operation estimates from measured latency/memory. `train.py` (Gate A) executes training/evaluation runs and smoke/overfit checks with seeded init, curriculum, checkpoint/resume via `runner.py`, and resource recording. `evaluate.py` and `aggregate.py` do not yet exist; evaluation lives in `train.evaluate`.

Use only relative repository paths in public JSON. Do not import or modify R1.E3. Validate changes with `py -m unittest discover -s experiments/r1e4/tests -v` from the repository root. All random streams must be explicitly seeded and all evaluation protocol fields versioned.
