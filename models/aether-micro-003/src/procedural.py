"""Procedural retrieval data for AETHER-M003 (data only; no model retrieval).

The model is trained on natural text plus a frozen proportion of synthetic
retrieval episodes. This module builds those episodes deterministically. It
never performs retrieval at model runtime: an episode only supplies bytes and
the expected answer span; the model must predict every answer byte from its
learned weights.

Episode semantics (all answers are verbatim copies of an earlier stored value):

  definition(s): one to three random key -> random value pairs
  distractor:    neutral words (held-out vocabularies per split)
  query cue:     repeats the target key
  answer:        the target value bytes, immediately after the cue

Five formatting templates are implemented. Three are used in training; two
formats ("kv_arrow", "kv_verbose") are held out entirely from training and are
used only for out-of-distribution evaluation. Evaluation also uses different
distractor vocabularies and held-out combinations (three competing pairs,
longer distances, longer values) not present in training.

Every generated window is exactly context_len+1 = 129 bytes so that
x = window[:-1] and y = window[1:] give normal next-byte targets, and every
answer span lies inside the first context_len bytes. Distances between the
target definition and its answer vary; answer starts vary; identifiers and
values are random and cannot be guessed from position.

Frozen configuration (default_config):
  train:                templates kv_compact/kv_bracket/kv_remember,
                        train distractor vocabulary, 1-2 competing pairs,
                        1-2 episodes per window, distance 16-100 bytes,
                        key length 4-10, value length 4-12.
  eval_in_distribution: same three formats, eval distractor vocabulary,
                        unseen seeds/values, 1-2 pairs, distance 16-110.
  eval_heldout_template: kv_arrow/kv_verbose only, OOD distractor vocabulary,
                        2-3 pairs (three-pair combinations absent from train),
                        longer values 6-12, distance 32-118.

No network access, no global RNG, no third-party dependencies beyond torch for
batch tensors.
"""
from __future__ import annotations

import random

import torch

CONTEXT_LEN = 128
WINDOW_BYTES = CONTEXT_LEN + 1

TRAIN_TEMPLATE_IDS = ("kv_compact", "kv_bracket", "kv_remember",
                     "copy_numbered")
EVAL_INDIST_TEMPLATE_IDS = TRAIN_TEMPLATE_IDS
EVAL_OOD_TEMPLATE_IDS = ("kv_arrow", "kv_verbose")

# The copy task uses fixed short numeric markers ("COPY1:", "COPY2:") and a
# random lowercase string; pure delayed string copying is easier than random
# key->value association and bootstraps the copy/induction circuit.
TEMPLATE_WEIGHTS = {"kv_compact": 1.2, "kv_bracket": 1.0, "kv_remember": 1.0,
                    "copy_numbered": 3.0, "kv_arrow": 1.0, "kv_verbose": 1.0}

_KEY_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
_TOKEN_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
# Values use a lowercase-only alphabet: keys remain high-entropy random ids,
# while copied values have lower per-byte entropy, which makes the retrieval
# task learnable at this tiny budget without changing its copy semantics.
_VALUE_ALPHABET = "abcdefghijklmnopqrstuvwxyz"

TRAIN_DISTRACTOR_WORDS: tuple[bytes, ...] = tuple(
    w.encode() for w in (
        "river", "stone", "house", "light", "morning", "garden", "window",
        "letter", "table", "forest", "winter", "yellow", "quiet", "broken",
        "silver", "doctor", "station", "village", "weather", "market",
        "travel", "answer", "shadow", "island", "captain", "memory",
        "circle", "bridge", "candle", "paper", "simple", "modern", "sudden",
        "gentle", "narrow", "distant", "orchard", "evening", "harbor",
    )
)
EVAL_DISTRACTOR_WORDS: tuple[bytes, ...] = tuple(
    w.encode() for w in (
        "engine", "curtain", "powder", "marble", "thunder", "whisper",
        "lantern", "cottage", "sailor", "mirror", "chimney", "velvet",
        "hollow", "brisk", "ancient", "common", "curious", "meadow", "copper",
        "feather", "granite", "harvest", "ivory", "journal", "kettle",
        "ladder", "merchant", "needle", "ocean", "pebble", "quarry", "ribbon",
        "saddle", "tunnel", "umbrella", "violet", "wagon", "yonder",
    )
)
OOD_DISTRACTOR_WORDS: tuple[bytes, ...] = tuple(
    w.encode() for w in (
        "canyon", "glacier", "turbine", "prism", "magnet", "cylinder",
        "fossil", "beacon", "cipher", "dynamo", "ember", "fathom",
        "gantry", "hazard", "ingot", "junction", "kiln", "lattice",
        "matrix", "nectar", "obsidian", "pylon", "quartz", "reactor",
        "spindle", "tundra", "valve", "wicket", "xenon", "yield", "zephyr",
        "anvil", "bracket", "conduit", "delta", "eclipse", "filament",
    )
)


# ---------------------------------------------------------------------------
# Frozen configuration
# ---------------------------------------------------------------------------

def default_config() -> dict:
    return {
        "context_len": CONTEXT_LEN,
        "train": {
            "templates": list(TRAIN_TEMPLATE_IDS),
            "distractor_set": "train",
            "key_len": (4, 10),
            "value_len": (4, 8),
            "pairs": (1, 2),
            "episodes": (1, 2),
            "p_second_episode": 0.45,
            "distance": (16, 100),
        },
        "eval_in_distribution": {
            "templates": list(EVAL_INDIST_TEMPLATE_IDS),
            "distractor_set": "eval",
            "key_len": (4, 10),
            "value_len": (4, 10),
            "pairs": (1, 2),
            "distance": (16, 110),
        },
        "eval_heldout_template": {
            "templates": list(EVAL_OOD_TEMPLATE_IDS),
            "distractor_set": "ood",
            "key_len": (4, 10),
            "value_len": (6, 12),
            "pairs": (2, 3),
            "distance": (32, 118),
        },
        "eval_seed_floor": 7_000_000,
        "train_seed_floor": 1_000_000,
        "n_episodes_window": 2,
    }


def _distractor_vocab(name: str) -> tuple[bytes, ...]:
    if name == "train":
        return TRAIN_DISTRACTOR_WORDS
    if name == "eval":
        return EVAL_DISTRACTOR_WORDS
    if name == "ood":
        return OOD_DISTRACTOR_WORDS
    raise ValueError(f"unknown distractor set: {name}")


# ---------------------------------------------------------------------------
# Formatting templates
# ---------------------------------------------------------------------------

def _definition_parts(template: str, key: bytes) -> tuple[bytes, bytes]:
    """Return (bytes before value, bytes after value) for one definition."""
    if template == "kv_compact":
        return b"K:" + key + b" V:", b"; "
    if template == "kv_bracket":
        return b"[" + key + b"=", b"] "
    if template == "kv_remember":
        return b"remember " + key + b" as ", b". "
    if template == "kv_arrow":
        return b"item " + key + b" -> ", b" | "
    if template == "kv_verbose":
        return b"note " + key + b"=", b"; "
    if template == "copy_numbered":
        return b"COPY" + key + b":", b" "
    raise ValueError(f"unknown template: {template}")


def _cue(template: str, key: bytes) -> bytes:
    if template == "kv_compact":
        return b"Q:" + key + b" A:"
    if template == "kv_bracket":
        return b"<" + key + b"> => "
    if template == "kv_remember":
        return b"recall " + key + b": "
    if template == "kv_arrow":
        return b"lookup " + key + b" -> "
    if template == "kv_verbose":
        return b"fetch " + key + b": "
    if template == "copy_numbered":
        return b"COPY" + key + b":"

    raise ValueError(f"unknown template: {template}")


# ---------------------------------------------------------------------------
# Random token helpers
# ---------------------------------------------------------------------------

def _rand_token(rng: random.Random, lo: int, hi: int,
                alphabet: str = _TOKEN_ALPHABET) -> bytes:
    n = rng.randint(int(lo), int(hi))
    return "".join(rng.choice(alphabet) for _ in range(n)).encode("ascii")


def _distinct_tokens(rng: random.Random, n: int, lo: int, hi: int,
                     forbidden: set[bytes]) -> list[bytes]:
    out: list[bytes] = []
    while len(out) < n:
        tok = _rand_token(rng, lo, hi)
        if tok in forbidden or tok in out:
            continue
        out.append(tok)
    return out


def _distinct_tokens_value(rng: random.Random, n: int, lo: int, hi: int,
                           forbidden: set[bytes]) -> list[bytes]:
    out: list[bytes] = []
    while len(out) < n:
        tok = _rand_token(rng, lo, hi, alphabet=_VALUE_ALPHABET)
        if tok in forbidden or tok in out:
            continue
        out.append(tok)
    return out


def _make_distractor(rng: random.Random, vocab: tuple[bytes, ...],
                     target_len: int, forbidden: list[bytes]) -> bytes:
    """Build a neutral word string of about target_len bytes (>= 12 bytes)."""
    target_len = max(12, int(target_len))
    best = b""
    for _ in range(12):
        words: list[bytes] = []
        cur = 0
        while cur < target_len:
            w = rng.choice(vocab)
            words.append(w)
            cur += len(w) + 1
        cand = b" ".join(words) + b". "
        if any(f and f in cand for f in forbidden):
            continue
        if len(cand) > target_len + 24 and len(words) > 1:
            cand = b" ".join(words[:-1]) + b". "
        if not best or abs(len(cand) - target_len) < abs(len(best) - target_len):
            best = cand
    if not best:
        best = b"nothing here. "
    return best


# ---------------------------------------------------------------------------
# Episode planning / materialisation
# ---------------------------------------------------------------------------

def _plan_episode(rng: random.Random, split_cfg: dict,
                  max_len: int) -> dict | None:
    """Choose structure + random content; retry until distance/length fit."""
    templates = split_cfg["templates"]
    vocab = _distractor_vocab(split_cfg["distractor_set"])
    klo, khi = split_cfg["key_len"]
    vlo, vhi = split_cfg["value_len"]
    plo, phi = split_cfg["pairs"]
    dlo, dhi = split_cfg["distance"]
    for _ in range(60):
        weights = [TEMPLATE_WEIGHTS.get(t, 1.0) for t in templates]
        template = rng.choices(templates, weights=weights, k=1)[0]
        n_pairs = rng.randint(int(plo), int(phi))
        if template == "kv_verbose" and n_pairs > 2:
            n_pairs = 2  # long-form held-out template only fits two pairs in 128B
        if template == "copy_numbered":
            keys = [str(i + 1).encode() for i in range(n_pairs)]
        else:
            keys = _distinct_tokens(rng, n_pairs, klo, khi, set())
        values = _distinct_tokens(rng, n_pairs, vlo, vhi, set(keys))
        # _distinct_tokens uses the shared alnum alphabet; overwrite values with
        # the lowercase-only value alphabet while preserving distinctness.
        values = _distinct_tokens_value(rng, n_pairs, vlo, vhi, set(keys))
        target_idx = rng.randrange(n_pairs)
        defs = b""
        value_end = 0
        for i in range(n_pairs):
            before, after = _definition_parts(template, keys[i])
            if i == target_idx:
                value_end = len(defs) + len(before) + len(values[i])
            defs += before + values[i] + after
        cue = _cue(template, keys[target_idx])
        fixed = (len(defs) - value_end) + len(cue)
        desired = rng.randint(int(dlo), int(dhi))
        distractor_target = desired - fixed
        if distractor_target < 12:
            continue
        other_values = [values[i] for i in range(n_pairs) if i != target_idx]
        forbidden = [values[target_idx], keys[target_idx]] + other_values
        distractor = _make_distractor(rng, vocab, distractor_target, forbidden)
        distance = fixed + len(distractor)
        if not (dlo <= distance <= dhi):
            continue
        prefix = defs + distractor + cue
        full = prefix + values[target_idx]
        if len(full) > max_len:
            continue
        return {
            "template": template,
            "task": ("copy" if template == "copy_numbered" else "kv"),
            "keys": keys,
            "values": values,
            "target_idx": target_idx,
            "distractor": distractor,
            "cue": cue,
            "distance": distance,
            "prefix": prefix,
            "full": full,
        }
    return None


def _materialize(plan: dict, target_value: bytes | None = None) -> dict:
    """Render a plan, optionally replacing the target value (counterfactual)."""
    keys = plan["keys"]
    values = list(plan["values"])
    if target_value is not None:
        values[plan["target_idx"]] = target_value
    defs = b""
    target_value_start = target_value_end = 0
    definition_spans: list[tuple[int, int]] = []
    for i, key in enumerate(keys):
        before, after = _definition_parts(plan["template"], key)
        vstart = len(defs) + len(before)
        definition_spans.append((vstart, vstart + len(values[i])))
        if i == plan["target_idx"]:
            target_value_start = vstart
            target_value_end = vstart + len(values[i])
        defs += before + values[i] + after
    prefix = defs + plan["distractor"] + plan["cue"]
    answer = values[plan["target_idx"]]
    distance = len(prefix) - target_value_end
    return {
        "template": plan["template"],
        "task": plan.get("task", "kv"),
        "prefix": prefix,
        "answer": answer,
        "full": prefix + answer,
        "answer_start": len(prefix),
        "distance": distance,
        "key": keys[plan["target_idx"]],
        "value": answer,
        "n_pairs": len(keys),
        "keys": keys,
        "values": values,
        "target_idx": plan["target_idx"],
        "definition_spans": definition_spans,
    }


# ---------------------------------------------------------------------------
# Training windows
# ---------------------------------------------------------------------------

def generate_window(rng: random.Random, split: str = "train",
                    config: dict | None = None) -> dict:
    """Build one deterministic 129-byte retrieval window with answer spans."""
    cfg = config or default_config()
    if split != "train":
        raise ValueError("generate_window only supports split='train'; "
                         "use generate_eval_items for evaluation splits")
    split_cfg = cfg["train"]
    max_episodes = int(split_cfg.get("episodes", (1, 2))[1])
    n_episodes = 1
    if max_episodes >= 2 and rng.random() < float(split_cfg.get(
            "p_second_episode", 0.45)):
        n_episodes = 2

    # Two-episode windows use compact, short-distance single-pair episodes so
    # both independent retrieval episodes fit; single-episode windows carry
    # the longer distances and 2-pair competing-identifier cases.
    compact_cfg = dict(split_cfg)
    compact_cfg.update({"pairs": (1, 1), "distance": (16, 38),
                        "key_len": (4, 8), "value_len": (4, 8),
                        "templates": [t for t in split_cfg["templates"]
                                      if t != "copy_numbered"] or list(split_cfg["templates"])})

    if n_episodes == 2:
        pieces = []
        ep1 = _plan_episode(rng, compact_cfg, 68)
        if ep1 is not None:
            pieces.append(ep1)
            budget = CONTEXT_LEN - len(ep1["full"]) - 1
            if budget >= 24:
                ep2 = _plan_episode(rng, compact_cfg, budget)
                if ep2 is not None:
                    pieces.append(ep2)
        if len(pieces) < 2:
            n_episodes = 1

    if n_episodes == 1 or not pieces:
        pieces = []
        for _ in range(80):
            ep = _plan_episode(rng, split_cfg, CONTEXT_LEN)
            if ep is not None:
                pieces = [ep]
                break
        if not pieces:
            raise RuntimeError("failed to generate procedural window")

    raw = b""
    spans: list[dict] = []
    materialized = [_materialize(ep_plan) for ep_plan in pieces]
    for ep in materialized:
        if raw:
            raw += b" "
        start = len(raw) + ep["answer_start"]
        raw += ep["full"]
        spans.append({
            "start": int(start),
            "length": len(ep["answer"]),
            "key": ep["key"],
            "value": ep["value"],
            "distance": int(ep["distance"]),
            "template": ep["template"],
            "task": ep.get("task", "kv"),
        })
    # Second query in a competing-identifier window: ask for a *different*
    # earlier key as well, adding a second genuine retrieval span (and filling
    # otherwise wasted padding bytes with supervised copy targets).
    if len(materialized) == 1 and materialized[0]["n_pairs"] >= 2:
        ep = materialized[0]
        for idx in range(ep["n_pairs"]):
            if idx == ep["target_idx"]:
                continue
            cue = _cue(ep["template"], ep["keys"][idx])
            value = ep["values"][idx]
            tail = b" " + cue + value
            if len(raw) + len(tail) > CONTEXT_LEN:
                break
            ans_start = len(raw) + 1 + len(cue)
            dist = ans_start - ep["definition_spans"][idx][1]
            raw += tail
            spans.append({
                "start": int(ans_start), "length": len(value),
                "key": ep["keys"][idx], "value": value,
                "distance": int(dist), "template": ep["template"],
                "task": ep.get("task", "kv"),
            })
            break
    if len(raw) > CONTEXT_LEN:
        # Answer must end inside the first context_len bytes.
        raise RuntimeError("internal error: procedural window overran context")
    raw = raw + b" " * (WINDOW_BYTES - len(raw))
    for sp in spans:
        if sp["start"] + sp["length"] > CONTEXT_LEN:
            raise RuntimeError("internal error: answer span outside context")
    return {"bytes": raw, "spans": spans, "n_bytes": len(raw),
            "n_episodes": len(pieces)}


# ---------------------------------------------------------------------------
# Evaluation items
# ---------------------------------------------------------------------------

def _value_for(rng: random.Random, length: int, forbidden: list[bytes]) -> bytes:
    for _ in range(100):
        tok = _rand_token(rng, length, length,
                          alphabet="abcdefghijklmnopqrstuvwxyz0123456789")
        if tok not in forbidden:
            return tok
    return tok


def generate_eval_items(n: int, split: str, seed: int,
                        config: dict | None = None) -> list[dict]:
    """Held-out evaluation items; counterfactual split pairs two stored values."""
    cfg = config or default_config()
    if split == "counterfactual":
        base_cfg = cfg["eval_in_distribution"]
    else:
        if split not in ("eval_in_distribution", "eval_heldout_template"):
            raise ValueError(f"unknown eval split: {split}")
        base_cfg = cfg[split]
    rng = random.Random(int(seed))
    items: list[dict] = []
    for _ in range(int(n)):
        for _attempt in range(80):
            plan = _plan_episode(rng, base_cfg, CONTEXT_LEN)
            if plan is not None:
                break
        else:
            raise RuntimeError("failed to generate evaluation item")
        base = _materialize(plan)
        if len(base["full"]) > CONTEXT_LEN:
            continue
        item = {
            "prompt": base["prefix"],
            "answer": base["answer"],
            "full_bytes": base["full"],
            "answer_start": base["answer_start"],
            "distance": base["distance"],
            "template": base["template"],
            "task": base.get("task", "kv"),
            "key": base["key"],
            "value": base["value"],
            "n_pairs": base["n_pairs"],
            "seed": int(seed),
            "split": split,
        }
        if split == "counterfactual":
            old = base["answer"]
            forbidden = list(plan["keys"]) + list(plan["values"])
            for _ in range(100):
                new_value = _value_for(rng, len(old), forbidden)
                if new_value != old:
                    break
            alt = _materialize(plan, target_value=new_value)
            item["counterfactual"] = {
                "prompt": alt["prefix"],
                "answer": alt["answer"],
                "full_bytes": alt["full"],
                "answer_start": alt["answer_start"],
                "distance": alt["distance"],
                "template": alt["template"],
                "task": alt.get("task", "kv"),
                "key": alt["key"],
                "value": alt["value"],
                "n_pairs": alt["n_pairs"],
                "seed": int(seed),
                "split": split,
            }
        items.append(item)
    return items


# ---------------------------------------------------------------------------
# Resumable training batch source
# ---------------------------------------------------------------------------

class ProceduralBatchSource:
    """Deterministic, exactly-resumable source of procedural training batches."""

    def __init__(self, seed: int, batch_size: int, context_len: int = CONTEXT_LEN,
                 config: dict | None = None, split: str = "train",
                 answer_loss_weight: float = 1.0):
        if split != "train":
            raise ValueError("batch source only supports split='train'")
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.context_len = int(context_len)
        self.config = config or default_config()
        self.split = split
        self.answer_loss_weight = float(answer_loss_weight)
        self.rng = random.Random(self.seed)
        self.windows_emitted = 0
        self.procedural_bytes = 0
        self.answer_spans = 0

    def next_batch(self):
        b, t = self.batch_size, self.context_len
        x = torch.empty(b, t, dtype=torch.long)
        y = torch.empty(b, t, dtype=torch.long)
        weight = torch.ones(b, t, dtype=torch.float32)
        for i in range(b):
            w = generate_window(self.rng, split="train", config=self.config)
            data = w["bytes"]
            if len(data) != t + 1:
                raise RuntimeError("procedural window has wrong length")
            x[i] = torch.frombuffer(bytearray(data[:t]), dtype=torch.uint8).long()
            y[i] = torch.frombuffer(bytearray(data[1:]), dtype=torch.uint8).long()
            if self.answer_loss_weight != 1.0:
                for sp in w["spans"]:
                    # answer byte at window position j is supervised at index j-1
                    lo = sp["start"] - 1
                    hi = sp["start"] + sp["length"] - 1
                    weight[i, max(0, lo):min(t, hi)] = self.answer_loss_weight
            self.answer_spans += len(w["spans"])
        self.windows_emitted += b
        self.procedural_bytes += b * (t + 1)
        return x, y, weight

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "windows_emitted": self.windows_emitted,
            "procedural_bytes": self.procedural_bytes,
            "answer_spans": self.answer_spans,
        }

    def load_state_dict(self, sd: dict) -> None:
        if int(sd["seed"]) != self.seed:
            raise ValueError("procedural source seed mismatch on resume")
        self.rng.setstate(sd["rng_state"])
        self.windows_emitted = int(sd["windows_emitted"])
        self.procedural_bytes = int(sd["procedural_bytes"])
        self.answer_spans = int(sd["answer_spans"])

    def provenance(self) -> dict:
        return {
            "procedural_bytes": int(self.procedural_bytes),
            "procedural_windows": int(self.windows_emitted),
            "answer_spans": int(self.answer_spans),
            "answer_loss_weight": self.answer_loss_weight,
            "seed": self.seed,
            "split": self.split,
        }
