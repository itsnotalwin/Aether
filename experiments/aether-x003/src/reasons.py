"""Shared machine-readable rejection-reason table (Phase A fix A2).

X002 defined REASONS at the bottom of `chains.py` *after* the
`if __name__ == "__main__"` block, so the driver only saw it when run as a
script and any import-order change broke it. X003 keeps one module-top
table here, imported by both the worker and every driver.
"""
from __future__ import annotations

REASONS = [
    "truncated_packet", "bad_magic", "unsupported_version", "invalid_status",
    "payload_length_mismatch", "crc_mismatch", "empty_payload", "repr_id_mismatch",
    "budget_exceeded", "unknown_encoding", "missing_codebook", "index_out_of_range",
    "invalid_scale", "invalid_op_id", "frame_too_large", "worker_timeout",
]

_REASON_INDEX = {name: i for i, name in enumerate(REASONS)}


def reason_index(reason: str) -> int:
    """Index of a reason string; unknown reasons map to 0 (truncated_packet)
    and are still logged worker-side, never silently invented."""
    return _REASON_INDEX.get(reason, 0)


def reason_name(index: int) -> str:
    if 0 <= index < len(REASONS):
        return REASONS[index]
    return "worker_reject"
