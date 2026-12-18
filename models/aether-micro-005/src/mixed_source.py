"""Frozen-ratio mixture of natural-language and procedural retrieval batches.

Training condition A (natural only): ratio = 0.0 -> every batch is natural.
Training condition B (natural + retrieval): a batch is procedural with
probability ratio (frozen at 0.15) and natural otherwise. Both conditions use
the SAME natural byte stream (same documents, order, and stream cursor logic);
condition B simply spends a frozen proportion of its supervised targets on
procedural episodes, so total processed bytes/targets are identical across
conditions while natural-language exposure differs by the frozen ratio. Counts
are reported separately.

Resume: the mixture RNG, counters, natural stream cursor, and procedural RNG
are all checkpointed, so a resumed run reproduces the exact remaining stream.
If the natural stream is exhausted before the byte budget, the driver rebuilds
a fresh natural epoch while preserving procedural RNG/counters (documented:
epochs are recorded).
"""
from __future__ import annotations

import torch


class MixedByteSource:
    def __init__(self, natural, procedural, ratio: float, seed: int,
                 batch_size: int, context_len: int):
        self.natural = natural
        self.procedural = procedural
        self.ratio = float(ratio)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.context_len = int(context_len)
        self.mix_rng = torch.Generator().manual_seed(self.seed)
        self.natural_batches = 0
        self.procedural_batches = 0
        self.natural_target_bytes = 0
        self.procedural_target_bytes = 0
        self.procedural_generated_bytes = 0
        self.epochs_completed = 0

    def next_batch(self):
        is_proc = (self.ratio > 0.0 and
                   float(torch.rand((), generator=self.mix_rng).item()) < self.ratio)
        if is_proc:
            x, y, weight = self.procedural.next_batch()
            self.procedural_batches += 1
            self.procedural_target_bytes += int(x.numel())
            self.procedural_generated_bytes += int(x.numel() + self.batch_size)
            return x, y, weight, "procedural"
        x, y = self.natural.next_batch()
        self.natural_batches += 1
        self.natural_target_bytes += int(x.numel())
        return x, y, torch.ones_like(x, dtype=torch.float32), "natural"

    def with_fresh_natural(self, natural) -> "MixedByteSource":
        """New natural epoch; preserve procedural RNG/counters and mix state."""
        new = MixedByteSource(natural, self.procedural, self.ratio, self.seed,
                              self.batch_size, self.context_len)
        new.mix_rng.set_state(self.mix_rng.get_state())
        new.natural_batches = self.natural_batches
        new.procedural_batches = self.procedural_batches
        new.natural_target_bytes = self.natural_target_bytes
        new.procedural_target_bytes = self.procedural_target_bytes
        new.procedural_generated_bytes = self.procedural_generated_bytes
        new.epochs_completed = self.epochs_completed + 1
        return new

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "ratio": self.ratio,
            "batch_size": self.batch_size,
            "context_len": self.context_len,
            "mix_rng_state": self.mix_rng.get_state(),
            "natural_batches": self.natural_batches,
            "procedural_batches": self.procedural_batches,
            "natural_target_bytes": self.natural_target_bytes,
            "procedural_target_bytes": self.procedural_target_bytes,
            "procedural_generated_bytes": self.procedural_generated_bytes,
            "epochs_completed": self.epochs_completed,
            "natural": (self.natural.state_dict()
                        if hasattr(self.natural, "state_dict") else None),
            "procedural": self.procedural.state_dict(),
        }

    def load_state_dict(self, sd: dict) -> None:
        if int(sd["seed"]) != self.seed:
            raise ValueError("mixed source seed mismatch on resume")
        if abs(float(sd["ratio"]) - self.ratio) > 1e-12:
            raise ValueError("mixed source procedural-ratio mismatch on resume")
        self.mix_rng.set_state(sd["mix_rng_state"])
        self.natural_batches = int(sd.get("natural_batches", 0))
        self.procedural_batches = int(sd.get("procedural_batches", 0))
        self.natural_target_bytes = int(sd.get("natural_target_bytes", 0))
        self.procedural_target_bytes = int(sd.get("procedural_target_bytes", 0))
        self.procedural_generated_bytes = int(
            sd.get("procedural_generated_bytes", 0))
        self.epochs_completed = int(sd.get("epochs_completed", 0))
        nat = sd.get("natural")
        if nat is not None and hasattr(self.natural, "load_state_dict"):
            self.natural.load_state_dict(nat)
        self.procedural.load_state_dict(sd["procedural"])

    def provenance(self) -> dict:
        total = self.natural_target_bytes + self.procedural_target_bytes
        return {
            "condition_ratio": self.ratio,
            "natural_batches": self.natural_batches,
            "procedural_batches": self.procedural_batches,
            "natural_target_bytes": self.natural_target_bytes,
            "procedural_target_bytes": self.procedural_target_bytes,
            "total_target_bytes": total,
            "realized_procedural_fraction": (
                self.procedural_target_bytes / total if total else 0.0),
            "procedural_generated_bytes": self.procedural_generated_bytes,
            "epochs_completed": self.epochs_completed,
            "natural_source": (self.natural.provenance()
                               if hasattr(self.natural, "provenance") else {}),
            "procedural_source": self.procedural.provenance(),
        }
