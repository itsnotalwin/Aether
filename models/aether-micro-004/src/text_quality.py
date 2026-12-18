"""Strict text-quality measurements (M003 correction of an M002 defect).

M002 hard-coded valid_utf8=True and always decoded with errors="replace", so
UTF-8 validity was never actually measured. Here validity comes from a strict
bytes.decode("utf-8"); replacement decoding is used only for word statistics
and display. Reports and manifests are scrubbed of machine-specific paths.
"""
from __future__ import annotations

import re

_REPLACEMENT = "\ufffd"

_WIN_USER_PATH = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+(?:\\[^\s\"']*)?")
_UNIX_HOME_PATH = re.compile(r"/(?:home|Users)/[^\s\"']+(?:/[^\s\"']*)?")
_ABS_REPO_PATH = re.compile(r"[A-Za-z]:\\(?:[^\s\"']+)?")


def utf8_report(data: bytes) -> dict:
    """Strict UTF-8 validity report; never assumes validity."""
    n = len(data)
    decoded = None
    error = None
    try:
        decoded = data.decode("utf-8", errors="strict")
        valid = True
    except UnicodeDecodeError as exc:
        valid = False
        error = f"{exc.reason} at byte {exc.start}"
    replaced = data.decode("utf-8", errors="replace")
    replacement_chars = replaced.count(_REPLACEMENT)
    # Longest prefix ending on a complete code point (incremental decoder).
    import codecs
    dec = codecs.getincrementaldecoder("utf-8")()
    consumed = 0
    for i, byte in enumerate(data):
        try:
            dec.decode(bytes((byte,)))
        except UnicodeDecodeError:
            break
        if not dec.getstate()[0]:
            consumed = i + 1
    return {
        "valid": bool(valid),
        "invalid": bool(not valid),
        "n_bytes": int(n),
        "decoded_chars": len(decoded) if decoded is not None else len(replaced),
        "replacement_chars": int(replacement_chars),
        "valid_prefix_bytes": int(consumed),
        "error": error,
    }


def generation_stats(data: bytes) -> dict:
    rep = utf8_report(data)
    text = data.decode("utf-8", errors="replace")
    words = text.split()
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    seen: set[tuple] = set()
    dups = 0
    for tg in trigrams:
        if tg in seen:
            dups += 1
        seen.add(tg)
    run = 0
    best_run = 0
    prev = None
    for b in data:
        if b == prev:
            run += 1
        else:
            prev = b
            run = 1
        best_run = max(best_run, run)
    return {
        "n_bytes": int(len(data)),
        "valid_utf8": rep["valid"],
        "utf8_invalid": rep["invalid"],
        "decoded_chars": rep["decoded_chars"],
        "replacement_chars": rep["replacement_chars"],
        "valid_prefix_bytes": rep["valid_prefix_bytes"],
        "utf8_error": rep["error"],
        "n_words": len(words),
        "unique_word_ratio": (len(set(words)) / len(words)) if words else 0.0,
        "repeated_trigram_rate": (dups / len(trigrams)) if trigrams else 0.0,
        "mean_word_len": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "max_byte_repeat_run": int(best_run),
        "has_sentence_punct": any(c in text for c in ".!?"),
    }


def assert_portable_text(text: str) -> str:
    """Scrub machine-specific absolute paths from reports; error if empty."""
    out = _WIN_USER_PATH.sub("<path>", text)
    out = _UNIX_HOME_PATH.sub("<path>", out)
    out = _ABS_REPO_PATH.sub("<path>", out)
    if not out.strip():
        raise ValueError("portable text would be empty")
    return out
