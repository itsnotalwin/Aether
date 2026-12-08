"""Run-identity and manifest auditing (M003 correction of an M002 defect).

M002-based workflows could skip an apparently completed run merely because its
files existed. M003 validates configuration identity, budget, milestone
metadata, and weights metadata before treating a run as complete. Any mismatch
makes the run invalid (no silent reuse).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TRAINING_FORMAT = "aether-m003-training-v1"
INFERENCE_FORMAT = "aether-m003-inference-v1"


def canonical_sha256(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_identity_subset(identity: dict, keys=None) -> dict:
    if keys is None:
        return dict(identity)
    return {k: identity[k] for k in keys if k in identity}


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _deep_equal(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    return a == b


def validate_completed_run(run_dir, expected_identity: dict,
                           required_milestones: list[int], *,
                           require_weights: bool = True) -> dict:
    run_dir = Path(run_dir)
    reasons: list[str] = []
    run = summary = None
    milestones_found: list[int] = []
    final_train_bytes = None
    checked: dict = {"run_dir": str(run_dir)}

    run_path = run_dir / "run.json"
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not run_path.exists():
        reasons.append("run.json missing")
    else:
        try:
            run = _load_json(run_path)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"run.json unreadable: {exc}")
    if not summary_path.exists():
        reasons.append("summary.json missing")
    else:
        try:
            summary = _load_json(summary_path)
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"summary.json unreadable: {exc}")

    if run is not None and summary is not None:
        for key, want in expected_identity.items():
            if key not in run:
                reasons.append(f"run.json missing identity field {key}")
            elif not _deep_equal(run[key], want):
                reasons.append(f"identity mismatch on {key}: run={run[key]!r} expected={want!r}")
        for key in ("arch", "seed", "model_config", "context_len", "batch_size",
                    "milestones_train_bytes"):
            if key not in run:
                reasons.append(f"run.json missing field {key}")
        if "total_steps" in run and "bytes_per_step" in run:
            final_train_bytes = int(run["total_steps"]) * int(run["bytes_per_step"])
        if "train_bytes_processed_total" in summary and final_train_bytes is not None:
            if int(summary["train_bytes_processed_total"]) != final_train_bytes:
                reasons.append("summary total bytes inconsistent with run.json budget")
        if required_milestones:
            target = max(int(x) for x in required_milestones)
            got = int(summary.get("train_bytes_processed_total", -1))
            final_train_bytes = got
            if got < target:
                reasons.append(f"budget short: {got} < required {target}")

    if not metrics_path.exists():
        reasons.append("metrics.jsonl missing")
    else:
        try:
            lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
        except Exception as exc:  # noqa: BLE001
            lines = []
            reasons.append(f"metrics.jsonl unreadable: {exc}")
        if not lines:
            reasons.append("metrics.jsonl empty")
        else:
            try:
                last = json.loads(lines[-1])
                if required_milestones and int(last.get("train_bytes", -1)) < max(required_milestones):
                    reasons.append("last metric record below required budget")
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"last metric record unreadable: {exc}")

    if required_milestones and summary is not None:
        recorded = summary.get("milestones", {}) or {}
        for m in required_milestones:
            m = int(m)
            if str(m) in recorded:
                milestones_found.append(m)
            elif (run_dir / f"milestone_{m}.pt").exists():
                milestones_found.append(m)
            else:
                reasons.append(f"required milestone {m} absent from summary and files")
            if require_weights:
                wpath = run_dir / f"milestone_{m}.weights.pt"
                if not wpath.exists():
                    reasons.append(f"milestone weights missing: {wpath.name}")
                else:
                    try:
                        import torch
                        payload = torch.load(wpath, map_location="cpu", weights_only=True)
                        meta = payload.get("metadata", {}) or {}
                        if payload.get("format") != INFERENCE_FORMAT:
                            reasons.append(f"{wpath.name}: wrong inference format")
                        if run is not None:
                            if int(meta.get("train_bytes", -1)) != m:
                                reasons.append(f"{wpath.name}: metadata train_bytes mismatch")
                            if int(meta.get("seed", -1)) != int(run.get("seed", -2)):
                                reasons.append(f"{wpath.name}: metadata seed mismatch")
                            if payload.get("config_identity_sha256") != canonical_sha256(
                                    payload.get("run_identity", {})):
                                reasons.append(f"{wpath.name}: internal config identity mismatch")
                            run_ident = payload.get("run_identity", {}) or {}
                            if run is not None:
                                for key, want in run_ident.items():
                                    if key in run and not _deep_equal(run[key], want):
                                        reasons.append(
                                            f"{wpath.name}: identity field {key} differs from run.json")
                    except Exception as exc:  # noqa: BLE001
                        reasons.append(f"{wpath.name}: unreadable weights metadata: {exc}")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "checked": checked,
        "run": run,
        "summary": summary,
        "milestones_found": sorted(set(milestones_found)),
        "final_train_bytes": final_train_bytes,
    }


def validate_manifest(manifest: dict, root) -> dict:
    root = Path(root)
    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    for entry in manifest.get("files", []):
        rel = entry.get("path")
        want = entry.get("sha256")
        if not rel or not want:
            mismatched.append(f"malformed entry: {entry!r}")
            continue
        p = root / rel
        checked += 1
        if not p.exists():
            missing.append(rel)
        elif sha256_file(p) != want:
            mismatched.append(rel)
    return {"valid": not missing and not mismatched, "missing": missing,
            "mismatched": mismatched, "checked": checked}
