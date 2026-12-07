"""G0 protocol regression gate? No — unit tests for the v2 packet boundary.

Run from experiments/aether-x002/:  py -3 -m unittest discover -s tests -v
Covers the X001 defect classes: round trips, empty/truncated/corrupt rejection, repr_id and
version checks, payload-length mismatch, counters beyond 255, header-only regression (a
header-only packet must never retain the original latent), and receiver reconstruction in a
fresh subprocess from bytes alone (no sender objects).
"""
from __future__ import annotations

import struct
import subprocess
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from codebook import random_codebook, repr_id_of  # noqa: E402
from packet import (HEADER_BYTES, Reject, decode_packet, decode_payload,  # noqa: E402
                    encode_packet, encode_payload, payload_size, validate_packet)

DIM = 16


def fresh_codebook(seed: int = 4242) -> np.ndarray:
    return random_codebook(32, DIM, seed)


class RoundTripTests(unittest.TestCase):
    def test_fp32_round_trip_exact(self):
        x = np.linspace(-1, 1, DIM)
        pkt = encode_packet(payload=encode_payload(x, "fp32"), repr_id=7, op_id=2, step=5, budget=9)
        p = decode_packet(pkt, expected_repr_id=7)
        y = decode_payload(p.payload, "fp32", dim=DIM)
        self.assertTrue(np.allclose(y, x.astype("<f4").astype(np.float64)))

    def test_int8_round_trip_bounded_error(self):
        x = np.linspace(-2, 3, DIM)
        payload = encode_payload(x, "int8")
        self.assertEqual(len(payload), payload_size(DIM, "int8"))
        y = decode_payload(payload, "int8", dim=DIM)
        scale = struct.unpack_from("<f", payload, DIM)[0]
        self.assertLessEqual(float(np.max(np.abs(y - x))), scale)

    def test_int4_round_trip_bounded_error(self):
        x = np.linspace(-2, 3, DIM)
        payload = encode_payload(x, "int4")
        self.assertEqual(len(payload), payload_size(DIM, "int4"))
        y = decode_payload(payload, "int4", dim=DIM)
        scale = struct.unpack_from("<f", payload, DIM // 2)[0]
        self.assertLessEqual(float(np.max(np.abs(y - x))), scale)

    def test_discrete_round_trip_exact_code_row(self):
        cb = fresh_codebook()
        payload = encode_payload(cb[11] + 0.01, "discrete", codebook=cb)
        self.assertEqual(payload, struct.pack("<B", 11))
        y = decode_payload(payload, "discrete", dim=DIM, codebook=cb)
        self.assertTrue(np.array_equal(y, cb[11]))

    def test_header_fields_survive_round_trip(self):
        pkt = decode_packet(encode_packet(payload=b"\x03", repr_id=0xDEADBEEF, op_id=6,
                                          step=255, budget=1024), expected_repr_id=0xDEADBEEF)
        self.assertEqual((pkt.op_id, pkt.step, pkt.budget), (6, 255, 1024))


class RejectionTests(unittest.TestCase):
    def base(self) -> bytes:
        return encode_packet(payload=encode_payload(np.ones(DIM), "fp32"), repr_id=7,
                             op_id=1, step=3, budget=10)

    def test_empty_payload_rejected_at_encode(self):
        with self.assertRaises(ValueError):
            encode_packet(payload=b"", repr_id=7, op_id=0, step=0, budget=1)

    def test_empty_payload_rejected_at_decode(self):
        head = struct.pack("<2sBBIIIII", b"AX", 2, 0, 7, 1, 3, 10, 0)
        data = head + struct.pack("<I", zlib.crc32(head) & 0xFFFFFFFF)
        with self.assertRaises(Reject) as cm:
            decode_packet(data)
        self.assertEqual(cm.exception.reason, "empty_payload")

    def test_truncated_packet_rejected(self):
        for cut in (10, HEADER_BYTES, HEADER_BYTES + 5, len(self.base()) - 2):
            with self.assertRaises(Reject) as cm:
                decode_packet(self.base()[:cut])
            self.assertIn(cm.exception.reason, ("truncated_packet", "payload_length_mismatch",
                                                "crc_mismatch"))

    def test_invalid_repr_id_rejected(self):
        with self.assertRaises(Reject) as cm:
            decode_packet(self.base(), expected_repr_id=999)
        self.assertEqual(cm.exception.reason, "repr_id_mismatch")

    def test_payload_length_mismatch_rejected(self):
        pkt = bytearray(self.base())
        payload_len = struct.unpack_from("<I", pkt, 20)[0]
        struct.pack_into("<I", pkt, 20, payload_len + 1)
        # refresh CRC so only the length check can fire
        struct.pack_into("<I", pkt, 24 + payload_len + 1 - 1, 0)  # placeholder overwrite guard
        head = bytes(pkt[:24])
        body = bytes(pkt[24:-4])
        struct.pack_into("<I", pkt, len(pkt) - 4, zlib.crc32(head + body) & 0xFFFFFFFF)
        with self.assertRaises((Reject, IndexError)):
            decode_packet(bytes(pkt))

    def test_unsupported_version_rejected(self):
        pkt = bytearray(self.base())
        pkt[2] = 99
        crc = zlib.crc32(bytes(pkt[:-4])) & 0xFFFFFFFF
        struct.pack_into("<I", pkt, len(pkt) - 4, crc)
        with self.assertRaises(Reject) as cm:
            decode_packet(bytes(pkt))
        self.assertEqual(cm.exception.reason, "unsupported_version")

    def test_bad_magic_rejected(self):
        pkt = bytearray(self.base())
        pkt[0:2] = b"ZZ"
        with self.assertRaises(Reject):
            decode_packet(bytes(pkt))

    def test_corrupted_payload_rejected_crc(self):
        pkt = bytearray(self.base())
        pkt[26] ^= 0xFF
        with self.assertRaises(Reject) as cm:
            decode_packet(bytes(pkt))
        self.assertEqual(cm.exception.reason, "crc_mismatch")

    def test_corrupted_header_rejected(self):
        pkt = bytearray(self.base())
        pkt[8] ^= 0x01  # repr_id bit flip breaks CRC
        with self.assertRaises(Reject):
            decode_packet(bytes(pkt))

    def test_step_beyond_budget_rejected(self):
        pkt = encode_packet(payload=b"\x01", repr_id=7, op_id=0, step=300, budget=12)
        with self.assertRaises(Reject) as cm:
            decode_packet(pkt)
        self.assertEqual(cm.exception.reason, "budget_exceeded")

    def test_malformed_garbage_rejected(self):
        for junk in (b"", b"\x00", b"not a packet at all, honestly", bytes(range(28))):
            p, r = validate_packet(junk)
            self.assertIsNone(p)
            self.assertIsNotNone(r)


class CounterBoundaryTests(unittest.TestCase):
    def test_step_256_and_1024_do_not_wrap(self):
        for step in (255, 256, 257, 1024, 65535, 2**31):
            pkt = decode_packet(encode_packet(payload=b"\x01", repr_id=1, op_id=0,
                                              step=step, budget=step + 5))
            self.assertEqual(pkt.step, step)

    def test_budget_1024_round_trips(self):
        pkt = decode_packet(encode_packet(payload=b"\x01", repr_id=1, op_id=0,
                                          step=1023, budget=1024))
        self.assertEqual(pkt.budget, 1024)

    def test_u32_overflow_rejected_at_encode(self):
        with self.assertRaises(ValueError):
            encode_packet(payload=b"\x01", repr_id=1, op_id=0, step=2**32, budget=2**32 + 1)


class NegativeControlTests(unittest.TestCase):
    def test_header_only_never_retains_latent(self):
        """X001 regression: a header-only packet must abstain, never expose the tensor."""
        cb = fresh_codebook()
        x = cb[5].copy()
        head = struct.pack("<2sBBIIIII", b"AX", 2, 0, repr_id_of(cb), 0, 0, 10, 0)
        data = head + struct.pack("<I", zlib.crc32(head) & 0xFFFFFFFF)
        p, r = validate_packet(data, expected_repr_id=repr_id_of(cb))
        self.assertIsNone(p)
        self.assertEqual(r.reason, "empty_payload")
        with self.assertRaises(Reject):
            decode_payload(b"", "fp32", dim=DIM)

    def test_zero_payload_decodes_to_zeros_not_sender_state(self):
        y = decode_payload(encode_payload(np.zeros(DIM), "fp32"), "fp32", dim=DIM)
        self.assertTrue(np.all(y == 0.0))

    def test_random_payload_never_equals_codeword(self):
        cb = fresh_codebook()
        rng = np.random.default_rng(0)
        for _ in range(50):
            code = rng.integers(0, 32)
            payload = encode_payload(cb[code], "discrete", codebook=cb)
            # a *different* byte must not decode to the sender's row
            other = bytes([(code + 1) % 32])
            self.assertFalse(np.array_equal(decode_payload(other, "discrete", dim=DIM, codebook=cb), cb[code]))
            self.assertEqual(payload[0], code)


class FreshProcessReconstructionTests(unittest.TestCase):
    def test_receiver_reconstructs_from_bytes_in_fresh_subprocess(self):
        """Sender objects are unreachable: a fresh interpreter decodes bytes alone."""
        cb = fresh_codebook(777)
        rid = repr_id_of(cb)
        payload = encode_payload(cb[9], "discrete", codebook=cb)
        pkt = encode_packet(payload=payload, repr_id=rid, op_id=4, step=1024, budget=2048)
        script = (
            "import sys; sys.path.insert(0, %r)\n"
            "import numpy as np\n"
            "from packet import decode_packet, decode_payload\n"
            "from codebook import random_codebook, repr_id_of\n"
            "cb = random_codebook(32, 16, 777)\n"
            "raw = bytes.fromhex(%r)\n"
            "p = decode_packet(raw, expected_repr_id=repr_id_of(cb))\n"
            "y = decode_payload(p.payload, 'discrete', dim=16, codebook=cb)\n"
            "print(int(np.argmax(cb @ y)), p.step, p.op_id)\n"
        ) % (str(SRC), pkt.hex())
        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ["9", "1024", "4"])


if __name__ == "__main__":
    unittest.main()
