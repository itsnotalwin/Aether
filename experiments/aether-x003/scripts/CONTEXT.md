# X003 scripts — context

Purpose: reproducibility checks for the X003 deliverable set.

- `verify_files.py` — asserts every required X003 file exists locally
  (non-empty) and, with `--remote-ref <ref-or-sha>`, is present in that
  commit's tree (`git ls-tree`). Run after push with the remote head SHA
  to prove no result file was left untracked.

How to run:
```sh
py -3 scripts/verify_files.py
py -3 scripts/verify_files.py --remote-ref origin/research/aether-x-001
```
