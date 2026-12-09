# .devcontainer — CONTEXT

Purpose: optional cloud CPU development for AETHER using GitHub Codespaces and the user's existing GitHub account. No Codespace is created by committing this configuration.

Key file: `devcontainer.json` selects a standard Python image and installs CPU-only PyTorch/NumPy into the gitignored workspace virtual environment on first manual Codespace creation.

Connections: `models/aether-micro-003/` training scripts accept the virtual environment's Python, e.g. `.venv/bin/python -m unittest discover -s models/aether-micro-003/tests -v` after changing into the model folder as documented.

Change and verify: do not add automatic training or artifact publication; no API keys or secrets. Verify the container build manually before claiming it works. Codespaces consumes account compute/storage quota while running; stop it when not needed and check billing settings. No GPU is assumed.