"""Phase A regression gate (X003): in-process codec tests + malformed-through-worker tests.

The through-worker tests spawn the real `worker3.py` subprocess and send
genuinely malformed frames over its pipe (fix A3), asserting a well-formed
FAIL reply carrying the right machine-readable reason, and then a valid
request succeeds on the **same** worker process (fix A4: controlled
rejection, continued availability). Byte accounting assertions cover both
framing prefixes in both directions (A5/A6); storage assertions use actual
dtypes (A7); frame-limit and counter-validation tests cover A9.

Run from experiments/aether-x003/:  py -3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import struct
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from chains3 import WorkerClient, hop_bytes  # noqa: E402
from codebook import random_codebook, repr_id_of  # noqa: E402
from packet3 import (  # noqa: E402
    FRAME_PREFIX_BYTES, MAX_FRAME_BYTES, PACKET_OVERHEAD_BYTES, Reject,
    decode_packet, decode_payload, encode_packet3, encode_payload,
    frame_bytes, packet_bytes, payload_size, round_trip_bytes, storage_bytes,
    validate_packet, validate_counters,
)
from reasons import REASONS, reason_index, reason_name  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
X002_CKPT = ROOT.parent / "aether-x002" / "results" / "checkpoints" / "perm32_seed0.npz"
DIM = 16


class AccountingTests(unittest.TestCase):
    def test_one_way_vs_round_trip_distinguished(self):
        for enc in ("fp32", "int8", "int4", "discrete"):
            plen = payload_size(DIM, enc)
            self.assertEqual(packet_bytes(plen), PACKET_OVERHEAD_BYTES + plen)
            self.assertEqual(frame_bytes(plen), FRAME_PREFIX_BYTES + PACKET_OVERHEAD_BYTES + plen)
            self.assertEqual(round_trip_bytes(plen, plen), 2 * frame_bytes(plen))
            self.assertGreater(round_trip_bytes(plen, plen), packet_bytes(plen))

    def test_hop_bytes_count_both_prefixes(self):
        req = encode_packet3(b"\x01" * 64, repr_id=1, op_id=0, step=0, budget=1)
        rep = encode_packet3(b"\x02" * 64, repr_id=1, op_id=0, step=1, budget=1)
        b = hop_bytes(req, rep)
        self.assertEqual(b["request_bytes"], FRAME_PREFIX_BYTES + len(req))
        self.assertEqual(b["reply_bytes"], FRAME_PREFIX_BYTES + len(rep))
        self.assertEqual(b["round_trip_bytes"], b["request_bytes"] + b["reply_bytes"])

    def test_storage_bytes_uses_actual_dtype(self):
        cb64 = random_codebook(32, DIM, 7)                      # float64
        cb32 = cb64.astype(np.float32)
        self.assertEqual(storage_bytes(cb64), 32 * DIM * 8)     # 4096
        self.assertEqual(storage_bytes(cb32), 32 * DIM * 4)     # 2048
        adapter = np.zeros((17, 16), dtype=np.float64)
        self.assertEqual(storage_bytes(adapter), 17 * 16 * 8)


class FrameAndCounterTests(unittest.TestCase):
    def test_encode_refuses_oversized_payload(self):
        with self.assertRaises(ValueError):
            encode_packet3(b"\x00" * (MAX_FRAME_BYTES), repr_id=1, op_id=0, step=0, budget=1)

    def test_counter_validation(self):
        validate_counters(7, 1024, 2048)  # fine
        with self.assertRaises(ValueError):
            validate_counters(0, 5, 4)    # step > budget
        with self.assertRaises(ValueError):
            validate_counters(2**32, 0, 1)
        with self.assertRaises(ValueError):
            encode_packet3(b"\x01", repr_id=1, op_id=0, step=9, budget=3)

    def test_reasons_table_is_module_top_and_complete(self):
        self.assertGreaterEqual(len(REASONS), 14)
        self.assertEqual(reason_name(reason_index("crc_mismatch")), "crc_mismatch")
        self.assertEqual(reason_name(10_000), "worker_reject")


class InProcessCodecTests(unittest.TestCase):
    def test_round_trip_each_encoding(self):
        cb = random_codebook(32, DIM, 99)
        x = cb[3]
        for enc in ("fp32", "int8", "int4", "discrete"):
            payload = encode_payload(x, enc, codebook=cb)
            wire = encode_packet3(payload, repr_id=repr_id_of(cb), op_id=1, step=0, budget=2)
            pkt, rej = validate_packet(wire, expected_repr_id=repr_id_of(cb))
            self.assertIsNone(rej, enc)
            y = decode_payload(pkt.payload, enc, DIM, codebook=cb)
            self.assertEqual(y.shape, (DIM,), enc)

    def test_header_only_never_retains_latent(self):
        head = struct.pack("<2sBBIIIII", b"AX", 2, 0, 7, 0, 0, 10, 0)
        data = head + struct.pack("<I", zlib.crc32(head) & 0xFFFFFFFF)
        pkt, rej = validate_packet(data)
        self.assertIsNone(pkt)
        self.assertEqual(rej.reason, "empty_payload")


@unittest.skipUnless(X002_CKPT.exists(), f"X002 checkpoint missing: {X002_CKPT}")
class ThroughWorkerTests(unittest.TestCase):
    """Malformed packets through the ACTUAL worker process (fix A3/A4)."""

    def setUp(self):
        self.client = WorkerClient(X002_CKPT, "fp32")
        # codebook the worker loaded (identical bytes as the checkpoint)
        z = np.load(str(X002_CKPT))
        self.cb = z["codebook"]
        self.rid = repr_id_of(self.cb)

    def tearDown(self):
        try:
            self.client.close()
        except Exception:
            pass

    def valid_wire(self, step=0):
        payload = encode_payload(self.cb[0], "fp32", codebook=self.cb)
        return encode_packet3(payload, repr_id=self.rid, op_id=0, step=step, budget=10)

    def assert_rejected_then_available(self, wire: bytes, expected_reason: str):
        reply = self.client.step(wire)
        pkt = decode_packet(reply, expected_repr_id=self.rid)
        self.assertEqual(pkt.status, 2, "worker must answer FAIL, well-formed")
        self.assertEqual(reason_name(pkt.payload[0]), expected_reason)
        self.assertTrue(self.client.alive(), "worker must survive a controlled rejection")
        # ... and serve the next valid request on the same process
        reply2 = self.client.step(self.valid_wire(step=pkt.step))
        pkt2 = decode_packet(reply2, expected_repr_id=self.rid)
        self.assertEqual(pkt2.status, 0)

    def test_bad_crc_rejected_then_available(self):
        wire = bytearray(self.valid_wire())
        wire[30] ^= 0xFF  # corrupt a payload byte; CRC no longer matches
        self.assert_rejected_then_available(bytes(wire), "crc_mismatch")

    def test_bad_magic_rejected_then_available(self):
        wire = bytearray(self.valid_wire())
        wire[0:2] = b"ZZ"
        # refresh CRC so only the magic check can fire
        struct.pack_into("<I", wire, len(wire) - 4, zlib.crc32(bytes(wire[:-4])) & 0xFFFFFFFF)
        self.assert_rejected_then_available(bytes(wire), "bad_magic")

    def test_repr_mismatch_rejected_then_available(self):
        payload = encode_payload(self.cb[1], "fp32", codebook=self.cb)
        wire = encode_packet3(payload, repr_id=self.rid + 1, op_id=0, step=0, budget=10)
        self.assert_rejected_then_available(wire, "repr_id_mismatch")

    def test_invalid_op_rejected_then_available(self):
        payload = encode_payload(self.cb[1], "fp32", codebook=self.cb)
        wire = encode_packet3(payload, repr_id=self.rid, op_id=999, step=0, budget=10)
        self.assert_rejected_then_available(wire, "invalid_op_id")

    def test_truncated_packet_rejected_then_available(self):
        wire = self.valid_wire()[:20]  # shorter than header+trailer
        self.assert_rejected_then_available(wire, "truncated_packet")

    def test_oversized_frame_rejected_and_worker_exits_cleanly(self):
        # Declare an over-limit frame: worker must reply FAIL(frame_too_large)
        # and exit 2 (stream desynchronized) rather than hang or read forever.
        self.client.proc.stdin.write(struct.pack("<I", MAX_FRAME_BYTES + 1))
        self.client.proc.stdin.flush()
        (n,) = struct.unpack("<I", self.client._read_exact_deadline(
            4, __import__("time").monotonic() + 30))
        reply = self.client._read_exact_deadline(n, __import__("time").monotonic() + 30)
        pkt = decode_packet(reply, expected_repr_id=self.rid)
        self.assertEqual(pkt.status, 2)
        self.assertEqual(reason_name(pkt.payload[0]), "frame_too_large")
        rc = self.client.proc.wait(timeout=30)
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
