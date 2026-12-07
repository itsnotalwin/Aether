"""X003 benchmark + codec regression tests (Phase C/D invariants).

Covers: independent-solver agreement over all 8x1024 transitions, op
properties (7 bijections, COND_INC many-to-one as documented), frozen
split guarantees, noncommutativity witness, codec round-trips, D5
storage accounting, actual-dtype storage, and module determinism.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import codecs3  # noqa: E402
import regops  # noqa: E402
import regops_alt  # noqa: E402
import splits3  # noqa: E402


class SolverTests(unittest.TestCase):
    def test_independent_solvers_agree_everywhere(self):
        for op in range(regops.N_OPS):
            for s in range(regops.N_STATES):
                self.assertEqual(regops.step(op, s), regops_alt.step_alt(op, s),
                                 f"op {op} state {s}")

    def test_seven_ops_bijective_cond_inc_not(self):
        for op in range(regops.N_OPS):
            image = {regops.step(op, s) for s in range(regops.N_STATES)}
            if regops.OP_NAMES[op] == "COND_INC":
                self.assertLess(len(image), regops.N_STATES)  # documented many-to-one
            else:
                self.assertEqual(len(image), regops.N_STATES)

    def test_noncommutativity_witness_nonempty(self):
        self.assertTrue(regops.noncommutativity_witness())

    def test_cond_inc_boundary(self):
        # (a,15) -> (a,16); (a-1,16) -> (a,16): the documented collision
        self.assertEqual(regops.step_pair(7, 5, 15), (5, 16))
        self.assertEqual(regops.step_pair(7, 4, 16), (5, 16))


class SplitTests(unittest.TestCase):
    def test_partition_guarantees(self):
        split = splits3.build_split()
        tr, va, te = set(split["train"]), set(split["validation"]), set(split["test"])
        self.assertEqual((len(tr), len(va), len(te)), (640, 192, 192))
        self.assertFalse(tr & va or tr & te or va & te)
        self.assertEqual({s // 32 for s in tr}, set(range(32)))
        self.assertEqual({s % 32 for s in tr}, set(range(32)))
        man = splits3.manifest(split)
        self.assertGreaterEqual(man["withheld_fraction"], 0.25)
        for op in range(regops.N_OPS):
            self.assertAlmostEqual(sum(man["target_overlap_train_inputs"][str(op)].values()), 1.0, places=3)


class CodecTests(unittest.TestCase):
    def test_d2_roundtrip_all_states(self):
        d2 = codecs3.FactoredCodebook(0)
        for s in range(regops.N_STATES):
            self.assertEqual(d2.decode_state(d2.encode(s)), s)

    def test_d1_roundtrip_all_states(self):
        d1 = codecs3.FullStateCodebook(0)
        for s in range(regops.N_STATES):
            self.assertEqual(d1.decode_state(d1.encode(s)), s)

    def test_d1_storage_dwarfs_d2(self):
        # memorization table vs shared component codebook, actual dtype
        self.assertGreater(codecs3.FullStateCodebook(0).storage_bytes(),
                           codecs3.FactoredCodebook(0).storage_bytes() * 10)

    def test_d5_storage_is_constants_only(self):
        eng = codecs3.SymbolicEngine()
        self.assertLessEqual(eng.storage_bytes(), 64)  # formula constants, no table

    def test_module_determinism(self):
        a = codecs3.make_module(0, 3)
        b = codecs3.make_module(0, 3)
        self.assertEqual(codecs3.state_hash(a), codecs3.state_hash(b))


if __name__ == "__main__":
    unittest.main()
