"""CNTK: the records of version 1 and the message of version 2, against the current pparse."""

import os
import random
import struct
import unittest

from tests.old import number, plain, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

V1, V2 = (os.path.join(FIXTURES, "cntk", n) for n in ("tiny_v1.cmf", "tiny_v2.model"))


class Cntk(Files):
    def one(self, data):
        r, n = opened(self.file(data, "a.dnn"), "ns+cntk:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_version_1_against_the_current_pparse(self):
        (old,) = values(self, "cntk:Cntk", V1)
        r, n = opened(V1, "ns+cntk:")
        self.assertEqual((number(r.store.node(n).value), errors(r, n)), ({"form": "v1", "version": old["version"], "node_count": old["node_count"]}, []))
        found = records(r, n)
        self.assertEqual([(v["label"], v["rows"], v["cols"], s) for k, v, s, _ in found if k == "tensor"], [(m["name"], m["rows"], m["cols"], (m["offset"], m["nbytes"])) for m in old["matrices"]])
        self.assertEqual([[v["node"], v["inputs"]] for k, v, _, _ in found if k == "relation"], [["x", []], ["W", []], ["z", ["W", "x"]]])
        self.assertEqual({v["group"]: v["nodes"] for k, v, _, _ in found if k == "group"}, old["groups"])
        self.assertEqual([v["texts"] for k, v, _, _ in found if k == "records"], [["float", "InputValue", "x", "float", "LearnableParameter", "W"], ["float", "Times", "z"]])
        self.assertEqual(read(r, V1, "ns+cntk:/W"), struct.pack("<4f", 1, 2, 3, 4))

    def test_version_2_against_the_current_pparse(self):
        (old,) = values(self, "cntk:Cntk", V2)
        r, n = opened(V2, "ns+cntk-v2:")
        self.assertEqual(errors(r, n), [])
        new = plain(r, r.store.children(n)[0])
        text = lambda v: {e["key"]: e for e in v["data"]}  # noqa: E731
        self.assertEqual((new["version"], sorted(text(new))), (old["model"]["version"], sorted(text(old["model"]))))

    def test_large_models_of_version_2(self):
        with open(V2, "rb") as f:
            data = f.read()
        r, n = opened(self.file(b"ktnc" + struct.pack("<I", len(data)) + data + b"12345678", "a.model"), "ns+cntk:")
        self.assertEqual([(k, v, s) for k, v, s, _ in records(r, n)], [("model", {"name": "model"}, (8, len(data))), ("payloads", {"name": "payloads"}, (8 + len(data), 8))])
        s, m = opened(V2, "ns+cntk-v2:")
        inner = r.store.children(r.store.children(n)[0])[0]
        self.assertEqual(plain(r, r.store.children(inner)[0]).keys(), plain(s, s.store.children(m)[0]).keys())

    def test_damaged(self):
        with open(V1, "rb") as f:
            data = f.read()
        wide = lambda t: (t + "\0").encode("utf-16-le")  # noqa: E731
        self.assertEqual(self.one(wide("BCN") + wide("BNodeList") + bytes(9))[2], ["unsupported"])
        self.assertEqual(self.one(data.replace(wide("EMAT"), wide("XMAT")))[2], ["malformed"])
        self.assertEqual(self.one(data + b"rest")[1][-1][0], "rest")
        # Between the nodes there can be much, and the word for an array in something else.
        more = data.replace(wide("BMAT"), wide("BMAT") + struct.pack("<Q", 3) + bytes(200000) + wide("BMAT"), 1)
        head, found, bad = self.one(more)
        self.assertEqual((bad, len([1 for f in found if f[0] == "tensor"])), ([], 1))
        rng = random.Random(1)
        for i in range(100):
            b = bytearray(data)
            struct.pack_into("<I", b, rng.randrange(len(b) - 4), rng.choice((0, 1, 1 << 31, 0xFFFFFFFF, rng.randrange(len(b)))))
            self.one(b)  # it ends

    def test_both_hosts(self):
        both(self, [], [V1, V2], whole=True)


if __name__ == "__main__":
    unittest.main()
