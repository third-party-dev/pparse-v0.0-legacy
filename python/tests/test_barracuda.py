"""Barracuda: layers and weights, against the current pparse."""

import os
import random
import struct
import unittest

from tests.old import OLD, number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

PATHS = [os.path.join(FIXTURES, "barracuda", n) for n in ("tiny.nn", "half_v18.nn")]
#: A model of Unity, of version 16; not a fixture here because it is not ours.
UNITY = os.path.join(OLD, "..", "tests", "data", "barracuda", "3DBall.nn")
KEYS = ("name", "type", "activation", "pads", "strides", "pool", "axis", "alpha", "beta", "inputs", "tensors")


class Barracuda(Files):
    def one(self, data):
        r, n = opened(self.file(data, "a.nn"), "ns+barracuda:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_against_the_current_pparse(self):
        paths = PATHS + [UNITY] * os.path.exists(UNITY)
        for path, old in zip(paths, values(self, "barracuda:Barracuda", *paths)):
            with self.subTest(path):
                r, n = opened(path, "ns+barracuda:")
                head, found = number(r.store.node(n).value), records(r, n)
                self.assertEqual(errors(r, n), [])
                self.assertEqual({k: head[k] for k in ("version", "inputs", "outputs", "memories")}, {k: old[k] for k in ("version", "inputs", "outputs", "memories")})
                self.assertEqual([v for k, v, _, _ in found if k == "layer"], [{k: v[k] for k in KEYS} for v in old["layers"]])
                ((value, span),) = [(v, s) for k, v, s, _ in found if k == "weights"]
                self.assertEqual((value["itemsize"], span), (old["item_size"], (old["data_offset"], old["data_length"])))
                about = [v for k, v, _, _ in found if k == "about"]
                if "trailer" in old:
                    self.assertEqual(about[0], dict(old["trailer"], metadata=[[k, v] for k, v in old["trailer"]["metadata"].items()], warnings=[["act", "note"]]))
                self.assertEqual(len(about), "trailer" in old)
                self.assertEqual(len(read(r, path, "ns+barracuda:/weights")), old["data_length"])

    def test_damaged(self):
        with open(PATHS[0], "rb") as f:
            data = f.read()
        self.assertEqual(self.one(struct.pack("<q", 15) + data[8:])[2], ["unsupported"])
        self.assertEqual(self.one(data + b"more")[1][-1][0], "rest")
        self.assertEqual(self.one(struct.pack("<qii", 20, 1, 4) + b"\x80" * 40)[2], ["malformed"])
        rng = random.Random(1)
        for i in range(100):
            b = bytearray(data)
            struct.pack_into("<I", b, rng.randrange(len(b) - 4), rng.choice((0, 1, 1 << 31, 0xFFFFFFFF, rng.randrange(len(b)))))
            self.one(b)  # it ends

    def test_both_hosts(self):
        both(self, [], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
