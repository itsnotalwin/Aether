# AETHER-X001 source
Owns task generation, exact solvers, codecs, modules, joint/independent systems, adapters,
packet serialization, training/evaluation, runners and aggregation. Public entry points are
`runner.py` (experiments) and `aggregate.py` (tables). `tasks.py` is the only place that
knows symbolic states; `runtime.py` must never import the solver. Test with
`py -m pytest tests -q`. Keep models tiny and CPU-only; one torch thread.
