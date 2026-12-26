"""MXNet: a list of arrays, against the current pparse."""

import os
import struct
import unittest

from tests.old import number, plain, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

NAMES = ("tiny-0000.params", "dense-v1.params", "scalar-v3.params")
PATHS = [os.path.join(FIXTURES, "mxnet", n) for n in NAMES]
HEAD = struct.pack("<QQ", 0x112, 0)


def array(shape=(2,), data=bytes(8), dtype=0, version=0xF993FAC9, storage=0):
    return struct.pack("<Ii", version, storage) + struct.pack("<i%dq" % len(shape), len(shape), *shape) + struct.pack("<iii", 1, 0, dtype) + data


class Mxnet(Files):
    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, values(self, "mxnet:Mxnet", *PATHS)):
            old = old.get("params", old)  # a graph is beside the first
            with self.subTest(path):
                r, n = opened(path, "ns+mxnet:")
                self.assertEqual((number(r.store.node(n).value), errors(r, n)), ({"count": old["count"]}, []))
                found = records(r, n)
                self.assertEqual(len(found), len(old["tensors"]))
                for (kind, v, span, parts), was in zip(found, old["tensors"]):
                    self.assertEqual((kind, span), ("tensor", (was["offset"], was["nbytes"])))
                    for new, key in (("index",) * 2, ("name",) * 2, ("version",) * 2, ("storage",) * 2, ("dtype", "type"), ("shape",) * 2, ("device",) * 2, ("device_id",) * 2):
                        self.assertEqual(v[new], was[key], new)
                    self.assertEqual(v.get("stored_shape", v["shape"]), was["stored_shape"])
                    self.assertEqual([(p["name"], p["dtype"], p["shape"], s) for _, p, s, _ in parts], [(a["name"], a["type"], a["shape"], (a["offset"], a["nbytes"])) for a in was["aux"]])
        self.assertEqual(read(*[opened(PATHS[0], "ns+mxnet:")[0], PATHS[0], "ns+mxnet:/arg:weight"]), struct.pack("<6f", *range(6)))

    def test_the_symbol(self):
        path = os.path.join(FIXTURES, "mxnet", "tiny-symbol.json")
        (old,) = values(self, "mxnet:Mxnet", path)
        r, n = opened(path, "ns+mxnet-symbol:")
        self.assertEqual([v["name"] for v in plain(r, r.store.children(n)[0])["nodes"]], [v["name"] for v in old["symbol"]["nodes"]])

    def one(self, data):
        r, n = opened(self.file(data, "a.params"), "ns+mxnet:")
        return records(r, n), [c for c, _ in errors(r, n)]

    def test_older_and_empty_arrays(self):
        old = struct.pack("<I2I3i", 2, 1, 2, 1, 0, 3) + b"ab"
        found, bad = self.one(HEAD + struct.pack("<Q", 3) + old + struct.pack("<I", 0) + struct.pack("<Iii", 0xF993FACA, 0, -1) + struct.pack("<Q", 0) + b"tail")
        self.assertEqual(([(k, (v or {}).get("name"), (v or {}).get("shape")) for k, v, _, _ in found], bad), ([("tensor", "0", [1, 2]), ("none", "1", None), ("none", "2", None), ("rest", None, None)], []))

    def test_damaged(self):
        names = struct.pack("<QQ", 1, 1) + b"x"
        one = struct.pack("<Q", 1)
        self.assertEqual(self.one(HEAD + one + array() + names)[1], [])
        for data, code in ((one + array(dtype=77) + names, "unsupported"), (one + array(storage=5) + names, "unsupported"), (one + array(shape=(-2,)) + names, "malformed"), (one + array(shape=(1 << 40, 1 << 40)) + names, "malformed"),
                           (one + array() + struct.pack("<Q", 2), "malformed"), (one + array() + struct.pack("<QQ", 1, 1 << 40), "malformed"), (struct.pack("<Q", 1 << 60), "truncated"), (one + array(shape=(1 << 30,)) + names, "truncated"),
                           (one + struct.pack("<I", 5000) + bytes(8), "malformed")):
            with self.subTest(data):
                self.assertEqual(self.one(HEAD + data)[1], [code])

    def test_both_hosts(self):
        both(self, [], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
