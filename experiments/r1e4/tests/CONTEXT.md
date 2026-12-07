# R1.E4 tests context

Standard-library `unittest` regression suite for corrected model semantics, gradients, masks, module visitation/failure, RIM-inspired behavior, SCRB-ACT, task solvers and shortcuts, configuration hashes, schema validation, duplicate detection, atomic writes and resume behavior.

Run from repository root: `py -m unittest discover -s experiments/r1e4/tests -v`. Tests use tiny CPU tensors and temporary directories; they must not alter historical or committed experimental results.
