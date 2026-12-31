"""Pure-Python unit tests for scripts/blender_rig0_live.py (no Blender, no game data)."""

import json
import math
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import blender_rig0_live as rl

A, B, OUT = (rl.joaat(n) for n in ("bone_a", "bone_b", "bone_out"))
REST = lambda: [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0)]


def blob(blocks, inputs, outputs):
    """Smallest RIG0 the parser accepts: four sections, synthetic program."""
    prog, table = b"", []
    for t, body in blocks:
        table.append(t << 24 | len(prog))
        prog += body
    chan = lambda k, l: struct.pack("<3I", k, 0, len(l)) + b"".join(struct.pack("<BBHI", *c) for c in l)
    secs = [struct.pack("<4I", rl.SEC_BLOCKS, 0, len(table), 0) + struct.pack("<%dI" % len(table), *table),
            chan(rl.SEC_INPUTS, inputs), chan(rl.SEC_OUTPUTS, outputs), struct.pack("<2I", rl.SEC_PROGRAM, 8 + len(prog)) + prog]
    off, pos = [], 0x14 + 4 * len(secs)
    for s in secs:
        off.append(pos)
        pos += len(s)
    return b"RIG0" + struct.pack("<4I", 0, 0, 0, len(secs)) + struct.pack("<%dI" % len(off), *off) + b"".join(secs)


def run(blocks, inputs, outputs, L):
    fn = rl.compile_rig(rl.Rig(blob(blocks, inputs, outputs), "t"), {A, B, OUT})
    L = {**{h: REST() for h in (A, B, OUT)}, **L}
    fn(L, {})
    return L


# registers: A translation 0..2, A rotation 4..7, B translation 8..10
INPUTS = [(0, 3, 0, A), (1, 3, 4, A), (0, 3, 8, B)]


class TestRig0(unittest.TestCase):
    def near(self, a, b):
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=6)

    def test_joaat(self):
        self.assertEqual(rl.joaat("SKEL_Head"), rl.joaat("skel_head"))

    def test_distance_scales_vector(self):
        # 0x57 distance(A, B) -> r20; 0x47 r20 * B -> r24
        L = run([(0x57, struct.pack("<3H", 0, 8, 20)), (0x47, struct.pack("<3H", 20, 8, 24))], INPUTS, [(0, 3, 24, OUT)],
                {A: [(1.0, 0.0, 0.0)] + REST()[1:], B: [(1.0, 3.0, 4.0)] + REST()[1:]})
        self.near(L[OUT][0], (5.0, 15.0, 20.0))

    def test_scalar_copy_and_subtract(self):
        # r20 = copy r8; r21 = r20 - r0; output reads r21, r22 (never written: 0), r23
        L = run([(0x23, struct.pack("<2H", 8, 20)), (0x44, struct.pack("<3H", 20, 0, 21))], INPUTS, [(0, 3, 21, OUT)],
                {A: [(2.0, 0.0, 0.0)] + REST()[1:], B: [(7.0, 0.0, 0.0)] + REST()[1:]})
        self.near(L[OUT][0], (5.0, 0.0, 0.0))

    def test_rotate(self):
        q = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
        L = run([(0x50, struct.pack("<3H", 4, 8, 20))], INPUTS, [(0, 3, 20, OUT)], {A: [REST()[0], q, REST()[2]], B: [(1.0, 0.0, 0.0)] + REST()[1:]})
        self.near(L[OUT][0], (0.0, 1.0, 0.0))

    def test_shape_delta_at_half_weight(self):
        # 0x86, one quaternion target: A rotation * (90 deg about Z) ^ 0.5
        s = math.sin(math.pi / 4)
        body = struct.pack("<4H", 0, 0, 1, 0) + struct.pack("<3H", 4, 20, 24) + struct.pack("<4f", 0, 0, s, s)
        L = run([(0x20, struct.pack("<Hf", 20, 0.5)), (0x86, body)], INPUTS, [(1, 3, 24, OUT)], {})
        self.near(L[OUT][1], (0, 0, math.sin(math.pi / 8), math.cos(math.pi / 8)))

    def test_outputs_written_after_reads(self):
        # A <- B and B <- A in one program swap; neither sees the other's result
        L = run([(0x24, struct.pack("<2H", 0, 20)), (0x24, struct.pack("<2H", 8, 24))], INPUTS, [(0, 3, 20, B), (0, 3, 24, A)],
                {A: [(1.0, 1.0, 1.0)] + REST()[1:], B: [(2.0, 2.0, 2.0)] + REST()[1:]})
        self.near(L[A][0], (2, 2, 2))
        self.near(L[B][0], (1, 1, 1))

    def test_unknown_block_is_refused(self):
        with self.assertRaises(ValueError):
            rl.decode(rl.Rig(blob([(0x7F, b"\0" * 8)], INPUTS, []), "t"))

    def test_chain_runs_in_file_order(self):
        copy = blob([(0x24, struct.pack("<2H", 8, 20))], INPUTS, [(0, 3, 20, A)])
        add = blob([(0x41, struct.pack("<3H", 0, 8, 20))], INPUTS, [(0, 3, 20, OUT)])
        with tempfile.TemporaryDirectory() as d:
            for n, b in (("a.rig", copy), ("b.rig", add)):
                with open(os.path.join(d, n), "wb") as f:
                    f.write(b)
            with open(os.path.join(d, "chain.json"), "w") as f:
                json.dump({"rigs": [{"file": "a.rig"}, {"file": "b.rig"}]}, f)
            c = rl.Chain(d, {A, B, OUT})
        self.assertEqual((c.read, c.driven), ({B}, {A, OUT}))
        L = {A: REST(), B: [(1.0, 2.0, 3.0)] + REST()[1:], OUT: REST()}
        c.run(L)
        self.near(L[OUT][0], (2, 4, 6))


if __name__ == "__main__":
    unittest.main()
