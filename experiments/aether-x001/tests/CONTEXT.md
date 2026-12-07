# AETHER-X001 tests
Independent validation of solvers and generators, overfit and composition gates, packet
byte accounting, adapter recovery, and leakage checks (runtime must not see symbolic state).
Run `py -m pytest experiments/aether-x001/tests -q`. Tests must not require pretrained
weights or network access.
