"""Deterministic configuration identity, atomic evidence and resume validation."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

import torch

SCHEMA_VERSION = "r1e4-result-v1"
EVALUATION_PROTOCOL = "r1e4-eval-v1"
REQUIRED_CONFIG_FIELDS = (
    "architecture", "task", "task_version", "source_commit", "source_digest", "seed",
    "width", "modules", "hops", "steps", "learning_rate", "batch_size",
    "routing_policy", "quantization", "failure", "evaluation_protocol_version",
)


class SchemaError(ValueError):
    pass


class DuplicateRun(RuntimeError):
    pass


class ResumeMismatch(RuntimeError):
    pass


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def normalize_config(config):
    cfg = copy.deepcopy(config)
    missing = [key for key in REQUIRED_CONFIG_FIELDS if key not in cfg]
    if missing:
        raise SchemaError(f"missing configuration fields: {missing}")
    if not isinstance(cfg["seed"], int) or cfg["seed"] < 0:
        raise SchemaError("seed must be a nonnegative integer")
    for key in ("width", "modules", "hops", "steps", "batch_size"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise SchemaError(f"{key} must be a positive integer")
    if not isinstance(cfg["learning_rate"], (int, float)) or cfg["learning_rate"] <= 0:
        raise SchemaError("learning_rate must be positive")
    if not isinstance(cfg["quantization"], dict) or not isinstance(cfg["failure"], dict):
        raise SchemaError("quantization and failure must be objects")
    # Round-trip rejects NaN, non-JSON values and non-string dictionary keys.
    return json.loads(canonical_json(cfg))


def config_hash(config):
    return hashlib.sha256(canonical_json(normalize_config(config)).encode("utf-8")).hexdigest()


def run_id(config):
    return config_hash(config)


def source_digest(source_dir=None):
    """Hash source relative names and bytes; absolute paths never enter the digest."""
    root = Path(source_dir) if source_dir else Path(__file__).resolve().parent
    digest = hashlib.sha256()
    files = sorted(p for p in root.glob("*.py") if p.is_file())
    if not files:
        raise SchemaError(f"no Python source files in {root}")
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def sanitize_error(text):
    value = str(text)
    value = re.sub(r"[A-Za-z]:\\[^\r\n\"']*", "<absolute-path>", value)
    value = re.sub(r"(?<![\w.])/(?:home|Users|root)/[^\r\n\"']*", "<absolute-path>", value)
    return value[-4000:]


def _atomic_write(path: Path, write_callback):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            write_callback(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path, payload):
    data = canonical_json(payload).encode("utf-8")
    _atomic_write(Path(path), lambda handle: handle.write(data))


def validate_result(record, expected_config=None):
    if not isinstance(record, dict):
        raise SchemaError("result must be an object")
    required = {"schema_version", "run_id", "config", "status", "metrics", "resources", "created_utc"}
    missing = required - set(record)
    if missing:
        raise SchemaError(f"result fields missing: {sorted(missing)}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise SchemaError("unsupported result schema")
    if record["status"] not in {"completed", "failed"}:
        raise SchemaError("status must be completed or failed")
    if not isinstance(record["metrics"], dict) or not isinstance(record["resources"], dict):
        raise SchemaError("metrics and resources must be objects")
    cfg = normalize_config(record["config"])
    if record["run_id"] != config_hash(cfg):
        raise SchemaError("run id does not match complete configuration")
    if expected_config is not None and canonical_json(cfg) != canonical_json(normalize_config(expected_config)):
        raise SchemaError("recorded configuration is not an exact requested match")
    if record["status"] == "failed" and not record.get("error"):
        raise SchemaError("failed result requires a sanitized error")
    return cfg


class ResultStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, config):
        return self.root / f"{run_id(config)}.json"

    def _records(self):
        records = []
        seen = {}
        for path in sorted(self.root.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                validate_result(record)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise SchemaError(f"invalid result JSON in {path.name}: {exc}") from exc
            rid = record["run_id"]
            if rid in seen:
                raise DuplicateRun(f"duplicate configuration in {seen[rid]} and {path.name}")
            seen[rid] = path.name
            records.append((path, record))
        return records

    def find(self, config):
        cfg = normalize_config(config)
        matches = []
        for path, record in self._records():
            if canonical_json(record["config"]) == canonical_json(cfg):
                if record["run_id"] != run_id(cfg) or path.name != self.path_for(cfg).name:
                    raise DuplicateRun(f"matching configuration stored under alias {path.name}")
                matches.append(record)
        if len(matches) > 1:
            raise DuplicateRun("configuration has multiple records")
        return matches[0] if matches else None

    def save(self, config, status="completed", metrics=None, resources=None,
             error=None, extra=None):
        cfg = normalize_config(config)
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id(cfg),
            "config": cfg,
            "status": status,
            "metrics": metrics or {},
            "resources": resources or {},
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if error is not None:
            record["error"] = sanitize_error(error)
        if extra:
            record.update(extra)
        validate_result(record)
        # Detect aliases as well as an existing canonical destination.
        existing = self.find(cfg)
        path = self.path_for(cfg)
        if existing is not None or path.exists():
            raise DuplicateRun(f"result already exists for {record['run_id']}")
        atomic_json(path, record)
        return record

    def completeness(self, expected_configs):
        expected = [normalize_config(c) for c in expected_configs]
        found = {record["run_id"]: record for _, record in self._records()}
        counts = {"completed": 0, "failed": 0, "missing": 0}
        missing, failed = [], []
        for cfg in expected:
            record = found.get(run_id(cfg))
            if record is None:
                counts["missing"] += 1
                missing.append(run_id(cfg))
            else:
                validate_result(record, expected_config=cfg)
                counts[record["status"]] += 1
                if record["status"] == "failed":
                    failed.append(run_id(cfg))
        return {"expected": len(expected), **counts, "missing_ids": missing, "failed_ids": failed,
                "unexpected_records": len(set(found) - {run_id(c) for c in expected})}


def save_checkpoint(path, config, model, optimizer, step, data_generator=None, python_rng=None,
                    routing_generator=None):
    cfg = normalize_config(config)
    if not 0 <= step <= cfg["steps"]:
        raise ResumeMismatch("checkpoint step outside configured training budget")
    payload = {"config_hash": config_hash(cfg), "step": step,
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "torch_rng_state": torch.get_rng_state(),
               "data_generator_state": data_generator.get_state() if data_generator is not None else None,
               "python_rng_state": python_rng.getstate() if python_rng is not None else None,
               "routing_generator_state": routing_generator.get_state() if routing_generator is not None else None}
    _atomic_write(Path(path), lambda handle: torch.save(payload, handle))


def load_checkpoint(path, config, model, optimizer, data_generator=None, python_rng=None,
                    routing_generator=None):
    cfg = normalize_config(config)
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("config_hash") != config_hash(cfg):
        raise ResumeMismatch("checkpoint configuration hash mismatch")
    step = payload.get("step")
    if not isinstance(step, int) or not 0 <= step <= cfg["steps"]:
        raise ResumeMismatch("invalid checkpoint step")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"])
    data_state = payload.get("data_generator_state")
    if data_state is not None and data_generator is not None:
        data_generator.set_state(data_state)
    python_state = payload.get("python_rng_state")
    if python_state is not None and python_rng is not None:
        python_rng.setstate(python_state)
    routing_state = payload.get("routing_generator_state")
    if routing_state is not None and routing_generator is not None:
        routing_generator.set_state(routing_state)
    if routing_generator is not None and hasattr(model, "set_routing_generator"):
        model.set_routing_generator(routing_generator)
    return step


def run_one(config, work_fn, store):
    """Execute once or return an exact existing record; retain sanitized failures."""
    existing = store.find(config)
    if existing is not None:
        return existing
    try:
        output = work_fn(config)
        if not isinstance(output, dict) or "metrics" not in output:
            raise SchemaError("work_fn must return at least a metrics object")
        return store.save(config, "completed", output["metrics"], output.get("resources"),
                          extra=output.get("extra"))
    except Exception as exc:
        record = store.save(config, "failed", {}, {}, f"{type(exc).__name__}: {exc}")
        return record
