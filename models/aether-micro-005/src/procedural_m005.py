"""AETHER-M005 procedural data: diversified training families + 16-split eval.

2x2 factorial data layer. Conditions:
  A  original recipe, no EOA   -> procedural_m003_frozen train split (verbatim)
  B  diversified,    no EOA    -> this module's diversified TRAIN families
  C  original,       EOA       -> A windows with EOA inserted after each answer
  D  diversified,    EOA       -> B windows with EOA inserted after each answer

EOA insertion is a deterministic function of a generated window (same
semantics as M004 _append_eoa_to_m003_window): spans shift correctly, every
answer ends with byte 0x00 inside the weighted span, and windows that cannot
fit a delimiter fall back to a fresh single-episode window. The procedural RNG
draw sequence is therefore aligned between the EOA and non-EOA cells of each
diversity level (paired-seed design, PROTOCOL.md S3).

Diversified TRAIN families (B/D cells only). All windows are 129 bytes;
answers are verbatim copies of earlier stored values (learned weights only —
this module never performs retrieval at model runtime):

  kv templates      kv_compact, kv_bracket, kv_remember, kv_arrow (held-in
                    from M004 OOD), kv_verbose (held-in from M004 OOD)
  copy              copy_numbered (delayed string copying)
  passage QA        short two-fact passages, questions about either fact
  dialogue QA       "A: ... B: ..." exchanges carrying facts, then a question
  json-like         {"key": "value", ...} records, then a key lookup
  table-like        "key | value" rows, then a row lookup
  compositional     two-hop: K1 -> K2, K2 -> value; asks for K1's value
  missing-info      cue asks for a key that was never defined; trained answer
                    is empty (EOA conditions) / end-of-window (non-EOA: the
                    target is the space-padding, i.e. nothing)

HELD OUT of diversified training (evaluation-only families — the model must
generalize to them, never memorize them):
  json_compact      {"k":"v"} without spaces, different key ordering
  table_pipe        "| key | value |" pipe-framed rows
  dialogue_human    "Alice: ... Bob: ..." named-speaker dialogue wording
  passage_where     "where is X?" passage variant (train has "what does .. keep?")
  and structural combinations (3 pairs x long distance x longer values x
  held-out wording) used by the combinations/combined_ood splits.

Evaluation (generate_eval_items_m005): 16 splits, each isolating one factor
from in_distribution except combined_ood (all factors). Seeds: selection
7,000,000+idx, test 6,000,000+idx (config.json). Counterfactual items pair
same-length stored-value replacements (both-answer correctness).
Missing-information items ask for an absent key; the correct free-length
answer is the empty string with immediate EOA.
"""
from __future__ import annotations

import random

import torch

# Reuse M003 frozen builders for KV/copy families (exact M003 semantics).
import procedural_m003_frozen as m003  # noqa: E402

CONTEXT_LEN = 128
WINDOW_BYTES = CONTEXT_LEN + 1
EOA_BYTE = 0

_VALUE_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_TOKEN_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


# ---------------------------------------------------------------------------
# Generic helpers (new families are self-contained; KV reuses m003 plans)
# ---------------------------------------------------------------------------

def _rand(rng: random.Random, n: int, alphabet: str) -> bytes:
    return "".join(rng.choice(alphabet) for _ in range(n)).encode("ascii")


def _distractor(rng: random.Random, vocab: tuple[bytes, ...],
                target_len: int, forbidden: list[bytes]) -> bytes:
    return m003._make_distractor(rng, vocab, max(12, int(target_len)), forbidden)


def _pad(raw: bytes) -> bytes:
    if len(raw) > CONTEXT_LEN:
        raise ValueError("window overruns context")
    return raw + b" " * (WINDOW_BYTES - len(raw))


def _span(start: int, value: bytes, key: bytes, distance: int,
          template: str, task: str) -> dict:
    return {"start": int(start), "length": len(value), "key": key,
            "value": value, "distance": int(distance),
            "template": template, "task": task}


def _window_from_full(raw_prefix: bytes, answer: bytes, answer_start: int,
                      key: bytes, value_end: int, template: str,
                      task: str) -> dict | None:
    """Assemble a padded window dict, or None if the episode does not fit."""
    if len(raw_prefix) + len(answer) > CONTEXT_LEN:
        return None
    full = raw_prefix + answer
    dist = len(raw_prefix) - value_end
    sp = _span(answer_start, answer, key, dist, template, task)
    return {"bytes": _pad(full), "spans": [sp], "n_bytes": WINDOW_BYTES,
            "n_episodes": 1}


# ---------------------------------------------------------------------------
# Diversified training families
# ---------------------------------------------------------------------------

# --- passage QA (train wording: "what does X keep?"; held-out: "where is ..?")

_PASSAGE_NAMES = ("anna", "ben", "cara", "dan", "elena", "felix", "gina", "hugo",
                  "irene", "jonas", "kira", "leo", "marta", "nils", "olga",
                  "pablo")
_PASSAGE_THINGS = ("harbor", "garden", "museum", "station", "market", "village",
                   "library", "school", "bridge", "tower", "orchard", "workshop")
_PASSAGE_ITEMS = ("red", "blue", "green", "old", "new", "small", "round",
                  "bright", "heavy", "soft", "plain", "striped")
_PASSAGE_PLACES = ("north", "south", "east", "west", "upper", "lower", "inner",
                   "outer")


def _passage_episode(rng: random.Random, holdout_wording: bool = False) -> dict | None:
    for _ in range(60):
        name = rng.choice(_PASSAGE_NAMES)
        thing = rng.choice(_PASSAGE_THINGS)
        item = rng.choice(_PASSAGE_ITEMS)
        place = rng.choice(_PASSAGE_PLACES)
        other_name = rng.choice([n for n in _PASSAGE_NAMES if n != name])
        other_thing = rng.choice([t for t in _PASSAGE_THINGS if t != thing])
        passage = (
            f"{name} keeps the {item} {thing}. "
            f"{other_name} keeps a {other_thing} nearby. "
            f"The {thing} stands in the {place} yard. "
        ).encode("ascii")
        if holdout_wording:
            # Held-out wording family: asks about location, not the item.
            cue = f"where is the {thing}? the {place} ".encode("ascii")
            answer = b"yard"
            template = "passage_where"
        elif rng.random() < 0.5:
            cue = f"what does {name} keep? the ".encode("ascii")
            answer = item.encode("ascii")
            template = "passage_what"
        else:
            cue = f"what does {other_name} keep? a ".encode("ascii")
            answer = other_thing.encode("ascii")
            template = "passage_what"
        full = passage + cue + answer
        if len(full) <= CONTEXT_LEN:
            return {"full": full,
                    "answer_start": len(passage) + len(cue),
                    "answer": answer, "template": template, "task": "passage",
                    "value_end": len(passage) - len(b"yard. ")}
    return None


# --- dialogue QA (train wording: "A:"/"B:" speakers)

def _dialogue_episode(rng: random.Random, holdout_wording: bool = False) -> dict | None:
    for _ in range(60):
        n1, n2 = rng.sample(_PASSAGE_NAMES, 2)
        t1, t2 = rng.sample(_PASSAGE_THINGS, 2)
        i1, i2 = rng.sample(_PASSAGE_ITEMS, 2)
        a1, a2 = rng.sample(_PASSAGE_PLACES, 2)
        if holdout_wording:
            dia = (f"{n1}: I keep the {i1} {t1}. {n2}: mine is in the {a2} "
                   f"{a1}. ").encode("ascii")
            cue = f"{n2}, where is yours? the ".encode("ascii")
            answer = a1.encode("ascii")
            template = "dialogue_human"
        else:
            dia = (f"A: {n1} keeps the {i1} {t1}. B: {n2} keeps a {i2} {t2}. "
                   f"A: the {t1} is in the {a1} yard. ").encode("ascii")
            if rng.random() < 0.5:
                cue = f"B: what does {n2} keep? a ".encode("ascii")
                answer = i2.encode("ascii")
            else:
                cue = f"B: where is the {t1}? the {a1} ".encode("ascii")
                answer = b"yard"
            template = "dialogue_qa"
        full = dia + cue + answer
        if len(full) <= CONTEXT_LEN:
            return {"full": full, "answer_start": len(dia) + len(cue),
                    "answer": answer, "template": template, "task": "dialogue",
                    "value_end": len(dia) - 6}
    return None


# --- JSON-like records (train wording: spaced; held-out: compact)

def _json_episode(rng: random.Random, holdout_wording: bool = False) -> dict | None:
    for _ in range(60):
        n_pairs = rng.randint(1, 3)
        keys = [_rand(rng, rng.randint(4, 8), _TOKEN_ALPHABET) for _ in range(n_pairs)]
        if len(set(keys)) != n_pairs:
            continue
        values = [_rand(rng, rng.randint(4, 8), _VALUE_ALPHABET) for _ in range(n_pairs)]
        if len(set(values)) != n_pairs or any(v in keys for v in values):
            continue
        tgt = rng.randrange(n_pairs)
        if holdout_wording:
            rec = b"{" + b",".join(b'"' + k + b'":"' + v + b'"'
                                    for k, v in zip(keys, values)) + b"} "
            cue = b'get "' + keys[tgt] + b'" -> "'
            template = "json_compact"
            tail = b'"'
        else:
            rec = b"{" + b", ".join(b'"' + k + b'": "' + v + b'"'
                                     for k, v in zip(keys, values)) + b"} "
            cue = b'lookup "' + keys[tgt] + b'": "'
            template = "json_like"
            tail = b'"'
        prefix = rec + cue
        full = prefix + values[tgt] + tail
        if len(full) <= CONTEXT_LEN:
            vpos = rec.index(values[tgt]) + len(values[tgt])
            return {"full": prefix + values[tgt],
                    "answer_start": len(prefix), "answer": values[tgt],
                    "template": template, "task": "json",
                    "value_end": vpos, "tail": tail}
    return None


# --- table-like records (train wording: "key | value"; held-out: pipe-framed)

def _table_episode(rng: random.Random, holdout_wording: bool = False) -> dict | None:
    for _ in range(60):
        n_pairs = rng.randint(1, 3)
        keys = [_rand(rng, rng.randint(4, 8), _TOKEN_ALPHABET) for _ in range(n_pairs)]
        if len(set(keys)) != n_pairs:
            continue
        values = [_rand(rng, rng.randint(4, 8), _VALUE_ALPHABET) for _ in range(n_pairs)]
        if len(set(values)) != n_pairs or any(v in keys for v in values):
            continue
        tgt = rng.randrange(n_pairs)
        if holdout_wording:
            rows = b"".join(b"| " + k + b" | " + v + b" |\n"
                            for k, v in zip(keys, values))
            cue = b"row " + keys[tgt] + b" = "
            template = "table_pipe"
        else:
            rows = b"".join(k + b" | " + v + b"\n" for k, v in zip(keys, values))
            cue = b"find " + keys[tgt] + b" | "
            template = "table_like"
        prefix = rows + cue
        full = prefix + values[tgt]
        if len(full) <= CONTEXT_LEN:
            vpos = rows.index(values[tgt]) + len(values[tgt])
            return {"full": full, "answer_start": len(prefix),
                    "answer": values[tgt], "template": template, "task": "table",
                    "value_end": vpos}
    return None


# --- compositional two-hop (diversified-only family)

def _compositional_episode(rng: random.Random) -> dict | None:
    for _ in range(60):
        k1 = _rand(rng, rng.randint(4, 7), _TOKEN_ALPHABET)
        k2 = _rand(rng, rng.randint(4, 7), _TOKEN_ALPHABET)
        if k1 == k2:
            continue
        val = _rand(rng, rng.randint(4, 8), _VALUE_ALPHABET)
        if val in (k1, k2):
            continue
        decoy_key = _rand(rng, rng.randint(4, 7), _TOKEN_ALPHABET)
        decoy_val = _rand(rng, rng.randint(4, 8), _VALUE_ALPHABET)
        defs = (b"K:" + k1 + b"->" + k2 + b"; K:" + decoy_key + b" V:" + decoy_val
                + b"; K:" + k2 + b" V:" + val + b"; ")
        cue = b"Q:" + k1 + b" A:"
        full = defs + cue + val
        if len(full) <= CONTEXT_LEN:
            vpos = len(defs) - 2 - len(val)
            return {"full": full, "answer_start": len(defs) + len(cue),
                    "answer": val, "template": "compositional", "task": "compositional",
                    "value_end": vpos}
    return None


# --- missing-information (cue asks for a key that was never defined)

def _missing_episode(rng: random.Random) -> dict | None:
    for _ in range(60):
        n_pairs = rng.randint(1, 2)
        keys = [_rand(rng, rng.randint(4, 8), _TOKEN_ALPHABET) for _ in range(n_pairs)]
        if len(set(keys)) != n_pairs:
            continue
        values = [_rand(rng, rng.randint(4, 8), _VALUE_ALPHABET) for _ in range(n_pairs)]
        if len(set(values)) != n_pairs or any(v in keys for v in values):
            continue
        absent = _rand(rng, rng.randint(4, 8), _TOKEN_ALPHABET)
        if absent in keys or absent in values:
            continue
        defs = b"".join(b"K:" + k + b" V:" + v + b"; " for k, v in zip(keys, values))
        cue = b"Q:" + absent + b" A:"
        full = defs + cue
        if len(full) <= CONTEXT_LEN:
            return {"full": full, "answer_start": len(full), "answer": b"",
                    "template": "missing_info", "task": "missing",
                    "value_end": len(full)}
    return None


def _episode_window(rng: random.Random, ep: dict, key: bytes = b"") -> dict | None:
    """Turn an episode dict into a padded window dict (or None if it overflows)."""
    if ep is None or len(ep["full"]) > CONTEXT_LEN:
        return None
    answer_start = int(ep["answer_start"])
    answer = ep["answer"]
    prefix = ep["full"][:answer_start]
    dist = len(prefix) - int(ep["value_end"])
    sp = _span(answer_start, answer, key, dist, ep["template"], ep["task"])
    return {"bytes": _pad(ep["full"]), "spans": [sp], "n_bytes": WINDOW_BYTES,
            "n_episodes": 1}


# --- diversified training window generator

DIVERSIFIED_TRAIN_TEMPLATES = (
    "kv_compact", "kv_bracket", "kv_remember", "kv_arrow", "kv_verbose",
    "copy_numbered", "passage_what", "dialogue_qa", "json_like", "table_like",
    "compositional", "missing_info",
)
DIVERSIFIED_HELDOUT_TEMPLATES = (
    "json_compact", "table_pipe", "dialogue_human", "passage_where",
)

_KV_TRAIN_CONFIG = {
    "templates": ["kv_compact", "kv_bracket", "kv_remember", "kv_arrow",
                  "kv_verbose", "copy_numbered"],
    "distractor_set": "train",
    "key_len": (4, 10), "value_len": (4, 8),
    "pairs": (1, 2), "episodes": (1, 2), "p_second_episode": 0.45,
    "distance": (16, 100),
}


def generate_diversified_window(rng: random.Random) -> dict:
    """One 129-byte diversified training window (answers WITHOUT EOA).

    Family draw: KV/copy 45%, passage 15%, dialogue 12%, json 10%, table 8%,
    compositional 5%, missing-info 5%. Retries bounded; overflow episodes are
    rejected (counted by the caller via provenance counters).
    """
    for _attempt in range(12):
        r = rng.random()
        if r < 0.45:
            cfg = m003.default_config()
            cfg["train"] = dict(_KV_TRAIN_CONFIG)
            try:
                w = m003.generate_window(rng, split="train", config=cfg)
            except RuntimeError:
                continue
            return w
        if r < 0.60:
            w = _episode_window(rng, _passage_episode(rng))
        elif r < 0.72:
            w = _episode_window(rng, _dialogue_episode(rng))
        elif r < 0.82:
            w = _episode_window(rng, _json_episode(rng))
        elif r < 0.90:
            w = _episode_window(rng, _table_episode(rng))
        elif r < 0.95:
            w = _episode_window(rng, _compositional_episode(rng))
        else:
            w = _episode_window(rng, _missing_episode(rng))
        if w is not None:
            return w
    raise RuntimeError("diversified window generation failed after retries")


def generate_original_window(rng: random.Random) -> dict:
    """One 129-byte original-recipe window (M004 condition A/B semantics)."""
    return m003.generate_window(rng, split="train")


# ---------------------------------------------------------------------------
# EOA insertion (deterministic function of a window; M004 semantics)
# ---------------------------------------------------------------------------

def append_eoa(window: dict) -> dict:
    """Insert EOA after every answer span; spans shift with cumulative offset.

    Falls back to lengthening nothing: if any span cannot take a delimiter
    inside the context, raise RuntimeError and let the caller retry with a
    fresh window (bounded). Missing-information spans have length 0: the EOA
    occupies the first padding byte after the cue, i.e. span length becomes 1
    with value = b"\\x00" — the trained empty-answer behaviour.
    """
    raw = bytearray(window["bytes"][:CONTEXT_LEN])
    spans = sorted(window["spans"], key=lambda s: s["start"])
    offset = 0
    new_spans = []
    for sp in spans:
        start = int(sp["start"]) + offset
        end = start + int(sp["length"])
        if end >= CONTEXT_LEN:
            raise RuntimeError("no room for EOA delimiter")
        raw.insert(end, EOA_BYTE)
        offset += 1
        new_spans.append({
            "start": int(start), "length": int(sp["length"] + 1),
            "key": sp["key"], "value": sp["value"] + bytes([EOA_BYTE]),
            "distance": int(sp["distance"]), "template": sp["template"],
            "task": sp.get("task", "kv")})
    raw = bytes(raw[:CONTEXT_LEN])
    out = raw + b" " * (WINDOW_BYTES - len(raw))
    for sp in new_spans:
        seg = out[sp["start"]:sp["start"] + sp["length"]]
        if seg != sp["value"] or out[sp["start"] + sp["length"] - 1] != EOA_BYTE:
            raise RuntimeError(f"EOA span validation failed: {sp} seg={seg!r}")
    return {"bytes": out, "spans": new_spans, "n_bytes": WINDOW_BYTES,
            "n_episodes": window.get("n_episodes", 1)}


# ---------------------------------------------------------------------------
# Resumable batch sources (paired-seed aligned across the EOA factor)
# ---------------------------------------------------------------------------

class _BaseBatchSource:
    """Shared batch assembly: answer spans weighted 20x (frozen)."""

    kind = "procedural_m005"

    def __init__(self, seed: int, batch_size: int, context_len: int = CONTEXT_LEN,
                 answer_loss_weight: float = 20.0, eoa: bool = False):
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.context_len = int(context_len)
        self.answer_loss_weight = float(answer_loss_weight)
        self.eoa = bool(eoa)
        self.rng = random.Random(self.seed)
        self.windows_emitted = 0
        self.procedural_bytes = 0
        self.answer_spans = 0
        self.eoa_supervised_positions = 0
        self.rejected_overflow = 0

    def _draw_window(self) -> dict:
        raise NotImplementedError

    def next_batch(self):
        b, t = self.batch_size, self.context_len
        x = torch.empty(b, t, dtype=torch.long)
        y = torch.empty(b, t, dtype=torch.long)
        weight = torch.ones(b, t, dtype=torch.float32)
        for i in range(b):
            w = self._draw_window()
            if self.eoa:
                for _attempt in range(8):
                    try:
                        w = append_eoa(w)
                        break
                    except RuntimeError:
                        self.rejected_overflow += 1
                        w = self._draw_window()
                else:
                    raise RuntimeError("EOA insertion failed after retries")
            data = w["bytes"]
            if len(data) != t + 1:
                raise RuntimeError("procedural window has wrong length")
            x[i] = torch.frombuffer(bytearray(data[:t]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(data[1:]), dtype=torch.uint8).long()
            for sp in w["spans"]:
                if self.answer_loss_weight != 1.0:
                    lo = sp["start"] - 1
                    hi = sp["start"] + sp["length"] - 1
                    weight[i, max(0, lo):min(t, hi)] = self.answer_loss_weight
                if self.eoa:
                    # Supervised positions added by EOA conditions = span
                    # length after insertion (answer bytes + the EOA byte).
                    self.eoa_supervised_positions += int(sp["length"])
            self.answer_spans += len(w["spans"])
        self.windows_emitted += b
        self.procedural_bytes += b * (t + 1)
        return x, y, weight

    def state_dict(self) -> dict:
        return {"seed": self.seed, "rng_state": self.rng.getstate(),
                "windows_emitted": self.windows_emitted,
                "procedural_bytes": self.procedural_bytes,
                "answer_spans": self.answer_spans,
                "eoa_supervised_positions": self.eoa_supervised_positions,
                "rejected_overflow": self.rejected_overflow,
                "eoa": self.eoa, "kind": self.kind}

    def load_state_dict(self, sd: dict) -> None:
        if int(sd["seed"]) != self.seed:
            raise ValueError("procedural source seed mismatch on resume")
        if bool(sd.get("eoa", False)) != self.eoa:
            raise ValueError("procedural source EOA flag mismatch on resume")
        self.rng.setstate(sd["rng_state"])
        self.windows_emitted = int(sd["windows_emitted"])
        self.procedural_bytes = int(sd["procedural_bytes"])
        self.answer_spans = int(sd["answer_spans"])
        self.eoa_supervised_positions = int(sd.get("eoa_supervised_positions", 0))
        self.rejected_overflow = int(sd.get("rejected_overflow", 0))

    def provenance(self) -> dict:
        return {"procedural_bytes": int(self.procedural_bytes),
                "procedural_windows": int(self.windows_emitted),
                "answer_spans": int(self.answer_spans),
                "eoa_supervised_positions": int(self.eoa_supervised_positions),
                "rejected_overflow_windows": int(self.rejected_overflow),
                "answer_loss_weight": self.answer_loss_weight,
                "eoa": self.eoa, "seed": self.seed, "kind": self.kind}


class OriginalBatchSource(_BaseBatchSource):
    """Conditions A/C: M003 frozen recipe (verbatim draw sequence)."""

    kind = "original_m005"

    def _draw_window(self) -> dict:
        return generate_original_window(self.rng)


class DiversifiedBatchSource(_BaseBatchSource):
    """Conditions B/D: diversified family mix (seed paired across EOA)."""

    kind = "diversified_m005"

    def _draw_window(self) -> dict:
        return generate_diversified_window(self.rng)


def make_procedural_source(condition: str, parent_seed: int, batch_size: int,
                           answer_loss_weight: float = 20.0):
    """Factory with the frozen paired-seed formulas (config.json factorial)."""
    diversified = condition in ("B", "D")
    eoa = condition in ("C", "D")
    seed = (980000 + int(parent_seed) * 1000) if diversified else \
           (970000 + int(parent_seed) * 1000)
    cls = DiversifiedBatchSource if diversified else OriginalBatchSource
    return cls(seed=seed, batch_size=batch_size,
               answer_loss_weight=answer_loss_weight, eoa=eoa)


# ---------------------------------------------------------------------------
# Evaluation splits (16; selection floor 7,000,000, test floor 6,000,000)
# ---------------------------------------------------------------------------

SELECTION_SEED_FLOOR = 7_000_000
TEST_SEED_FLOOR = 6_000_000

EVAL_SPLITS = (
    "in_distribution", "unseen_values", "unseen_keys", "unseen_formatting",
    "distance", "longer_answers", "competing", "combinations", "combined_ood",
    "counterfactual", "compositional", "missing_information", "passage_qa",
    "dialogue_qa", "json_qa", "table_qa",
)

# Factor-isolating KV configs (all other factors at in-distribution levels).
_KV_EVAL_BASE = {
    "templates": list(m003.TRAIN_TEMPLATE_IDS),
    "distractor_set": "eval",
    "key_len": (4, 10), "value_len": (4, 10),
    "pairs": (1, 2), "distance": (16, 110),
}


def _kv_eval_config(split: str) -> dict:
    cfg = dict(_KV_EVAL_BASE)
    if split == "unseen_values":
        cfg.update({"value_len": (6, 10)})
    elif split == "unseen_keys":
        cfg.update({"key_len": (11, 14), "value_len": (4, 8)})
    elif split == "unseen_formatting":
        cfg.update({"templates": ["kv_arrow", "kv_verbose"],
                    "distractor_set": "ood", "pairs": (1, 2),
                    "value_len": (4, 10), "distance": (16, 110)})
    elif split == "distance":
        cfg.update({"distance": (96, 118),
                    "templates": ["kv_compact", "kv_bracket", "kv_remember"]})
    elif split == "longer_answers":
        cfg.update({"value_len": (10, 12)})
    elif split == "competing":
        cfg.update({"pairs": (3, 3),
                    "templates": ["kv_compact", "kv_bracket", "kv_remember"]})
    elif split == "combinations":
        cfg.update({"templates": ["kv_arrow", "kv_verbose"],
                    "distractor_set": "ood", "pairs": (3, 3),
                    "distance": (64, 118), "value_len": (8, 12),
                    "key_len": (6, 12)})
    elif split == "combined_ood":
        cfg.update({"templates": ["kv_arrow", "kv_verbose"],
                    "distractor_set": "ood", "pairs": (2, 3),
                    "distance": (48, 118), "value_len": (6, 12),
                    "key_len": (6, 12)})
    elif split in ("in_distribution", "counterfactual"):
        pass
    else:
        raise ValueError(f"unknown KV eval split: {split}")
    return cfg


def _kv_items(rng: random.Random, n: int, split: str, seed: int) -> list[dict]:
    cfg = _kv_eval_config(split)
    base_cfg = _kv_eval_config("in_distribution") if split == "counterfactual" else cfg
    items: list[dict] = []
    attempts = 0
    while len(items) < n and attempts < n * 40:
        attempts += 1
        plan = None
        base = None
        for _ in range(80):
            p = m003._plan_episode(rng, base_cfg, CONTEXT_LEN)
            if p is None:
                continue
            mat = m003._materialize(p)
            if len(mat["full"]) > CONTEXT_LEN:
                continue
            plan = p
            base = mat
            break
        if plan is None:
            continue
        if split == "unseen_values":
            lens = [len(v) for v in plan["values"]]
            vals = [_rand(rng, ln, _TOKEN_ALPHABET) for ln in lens]
            if len(set(vals)) != len(vals):
                continue
            target_val = vals[plan["target_idx"]]
            if not any(c.isdigit() for c in target_val.decode("ascii")):
                pos = rng.randrange(len(target_val))
                vals[plan["target_idx"]] = (
                    target_val[:pos] + str(rng.randrange(10)).encode("ascii")
                    + target_val[pos + 1:])
            if len(set(vals)) != len(vals) or plan["keys"][plan["target_idx"]] in vals:
                continue
            plan = dict(plan)
            plan["values"] = vals
        if base is None:
            base = m003._materialize(plan)
        item = {"prompt": base["prefix"], "answer": base["answer"],
                "full_bytes": base["full"], "answer_start": base["answer_start"],
                "distance": base["distance"], "template": base["template"],
                "task": base.get("task", "kv"), "key": base["key"],
                "value": base["value"], "n_pairs": base["n_pairs"],
                "seed": int(seed), "split": split}
        if split == "counterfactual":
            old = base["answer"]
            forbidden = list(plan["keys"]) + list(plan["values"])
            new_value = old
            for _ in range(100):
                cand = _rand(rng, len(old), _VALUE_ALPHABET)
                if cand not in forbidden and cand != old:
                    new_value = cand
                    break
            alt = m003._materialize(plan, target_value=new_value)
            item["counterfactual"] = {
                "prompt": alt["prefix"], "answer": alt["answer"],
                "full_bytes": alt["full"], "answer_start": alt["answer_start"],
                "distance": alt["distance"], "template": alt["template"],
                "task": alt.get("task", "kv"), "key": alt["key"],
                "value": alt["value"], "n_pairs": alt["n_pairs"],
                "seed": int(seed), "split": split}
        items.append(item)
    if len(items) < n:
        raise RuntimeError(f"could only generate {len(items)}/{n} KV items for {split}")
    return items


def _episode_items(rng: random.Random, n: int, split: str, seed: int,
                   builder, holdout_wording: bool) -> list[dict]:
    items: list[dict] = []
    attempts = 0
    while len(items) < n and attempts < n * 40:
        attempts += 1
        ep = builder(rng, holdout_wording) if holdout_wording else builder(rng)
        if ep is None:
            continue
        prefix = ep["full"][:ep["answer_start"]]
        item = {"prompt": prefix, "answer": ep["answer"],
                "full_bytes": ep["full"], "answer_start": ep["answer_start"],
                "distance": len(prefix) - ep["value_end"],
                "template": ep["template"], "task": ep["task"],
                "key": b"", "value": ep["answer"], "n_pairs": 0,
                "seed": int(seed), "split": split}
        items.append(item)
    if len(items) < n:
        raise RuntimeError(f"could only generate {len(items)}/{n} items for {split}")
    return items


def generate_eval_items_m005(n: int, split: str, seed: int) -> list[dict]:
    """Held-out items for one M005 split (fresh seeds; see config.json)."""
    if split not in EVAL_SPLITS:
        raise ValueError(f"unknown M005 eval split: {split}")
    rng = random.Random(int(seed))
    kv_splits = ("in_distribution", "unseen_values", "unseen_keys",
                 "unseen_formatting", "distance", "longer_answers",
                 "competing", "combinations", "combined_ood", "counterfactual")
    if split in kv_splits:
        return _kv_items(rng, n, split, seed)
    if split == "compositional":
        return _episode_items(rng, n, split, seed, _compositional_episode, False)
    if split == "missing_information":
        return _episode_items(rng, n, split, seed, _missing_episode, False)
    if split == "passage_qa":
        # Train-wording and held-out-wording passage items, mixed 50/50 so the
        # split measures passage extraction AND the held-out wording transfer.
        got = _episode_items(rng, n // 2, split, seed, _passage_episode, False)
        got += _episode_items(rng, n - n // 2, split, seed, _passage_episode, True)
        return got
    if split == "dialogue_qa":
        got = _episode_items(rng, n // 2, split, seed, _dialogue_episode, False)
        got += _episode_items(rng, n - n // 2, split, seed, _dialogue_episode, True)
        return got
    if split == "json_qa":
        got = _episode_items(rng, n // 2, split, seed, _json_episode, False)
        got += _episode_items(rng, n - n // 2, split, seed, _json_episode, True)
        return got
    if split == "table_qa":
        got = _episode_items(rng, n // 2, split, seed, _table_episode, False)
        got += _episode_items(rng, n - n // 2, split, seed, _table_episode, True)
        return got
    raise AssertionError(split)  # unreachable; EVAL_SPLITS guard above
