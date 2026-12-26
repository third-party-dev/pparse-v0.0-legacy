"""ncnn: graphs as text and in binary, against the current pparse, and bytes that say nothing by themselves (the plugin bytes)."""

import os
import struct
import tempfile
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_truncation import FIXTURES

TEXT, BINARY, WEIGHTS = (os.path.join(FIXTURES, "ncnn", "tiny." + n) for n in ("param", "param.bin", "bin"))


class Files(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def file(self, data, name):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
        return path


class Ncnn(Files):
    def graph(self, data, name="a.param"):
        r, n = opened(self.file(data, name), "ns+ncnn:")
        return number(r.store.node(n).value), records(r, n), errors(r, n)

    def test_against_the_current_pparse(self):
        for path, old in zip((TEXT, BINARY), values(self, "ncnn:Ncnn", TEXT, BINARY)):
            r, n = opened(path, "ns+ncnn:")
            head, layers = number(r.store.node(n).value), records(r, n)
            self.assertEqual(errors(r, n), [])
            self.assertEqual(head, {k: old[k] for k in ("encoding", "layer_count", "blob_count")})
            self.assertEqual(len(layers), len(old["layers"]))
            for (kind, value, span, _), was in zip(layers, old["layers"]):
                self.assertEqual(kind, "layer")
                self.assertEqual([str(b) for b in value["inputs"] + value["outputs"]], [str(b) for b in was["inputs"] + was["outputs"]])
                self.assertEqual(value["params"], was["params"])
                self.assertEqual(value.get("name", was["name"]), was["name"])
                if "type_index" not in value:
                    self.assertEqual(value["type"], was["type"])

    def test_text(self):
        head, layers, bad = self.graph('7767517\r\n4 3\n\npnnx.Input in 0 1 a #a=(1,3)f32\nnn.Linear fc 1 1 a b bias=True @weight=(4,3)f32 $x=a\nT t 0 0 6="a b" 1=1e-1 2=1,2 -23303=0 4=nan\n'
                                       "X x 0 1 c 0=1 0=2 -23305=2,1.5,3\n   \nmore")
        self.assertEqual((head["layer_count"], bad), (4, []))
        self.assertEqual([v and v["params"] for _, v, _, _ in layers], [
            {"#a": "(1,3)f32"}, {"bias": "True", "@weight": "(4,3)f32", "$x": "a"}, {"6": "a b", "1": 0.1, "2": [1, 2], "3": [], "4": "nan"}, {"0": 2, "5": [1.5, 3]}, None])
        self.assertEqual(layers[-1][0], "rest")

    def test_the_first_releases(self):
        head, layers, bad = self.graph("2 1\nInput data 0 1 data 3 227 227\nReLU r 1 0 data 0.5\n")
        self.assertEqual((head, bad), ({"encoding": "text", "layer_count": 2, "blob_count": 1}, []))
        self.assertEqual([v["params"] for _, v, _, _ in layers], [{"0": 3, "1": 227, "2": 227}, {"0": 0.5}])

    def test_damaged_text(self):
        for data, code in (("7767517\n2 1\nA a 0 0\n", "truncated"), ("7767517\n1 1\nA a 0 0", "truncated"), ("7767517\n1 1\nA a 2 0 x\n", "malformed"), ("7767517\n1 1\nA a b c\n", "malformed"),
                           ("7767517\n0 1\n", "malformed"), ("7767517\n9999999 1\n", "malformed"), ("7767518\n1 1\n", "malformed"), ("7767517\nx y\n", "malformed")):
            with self.subTest(data):
                self.assertEqual([c for c, _ in self.graph(data)[2]], [code])
        # Only the layer has the error.
        r, n = opened(self.file("7767517\n2 1\nA a 0 0 -23301=3,1\nB b 0 0 0=1\n", "b.param"), "ns+ncnn:")
        self.assertEqual([[c for c, _ in errors(r, c)] for c in r.store.children(n)], [["malformed"], []])

    def test_damaged_binary(self):
        w = lambda *n: struct.pack("<%di" % len(n), *n)  # noqa: E731
        head = w(7767517, 1, 2)
        for data, code in ((w(-5, 0, 0, -233), "malformed"), (w(0, 1, 0, 2, -233), "malformed"), (w(0, 0, 0, 40, 1, -233), "malformed"), (w(0, 0, 0, -23300, 1 << 28), "malformed"),
                           (w(0, 0, 0, 1), "truncated"), (w(0, 1 << 30, 0), "malformed"), (w(0, 0, 0, -23401, 300), "malformed"), (w(0, 100000, 0), "truncated")):
            with self.subTest(data):
                self.assertEqual([c for c, _ in self.graph(head + data, "a.param.bin")[2]], [code])
        head, layers, bad = self.graph(w(7767517, 2, 2) + w(300, 0, 1, 1, -23300, 0, -23401, 2) + b"ab\0\0" + w(-23402, 0, -233) + w(200, 0, 0, -233), "a.param.bin")
        self.assertEqual(([(v["type"], v["params"]) for _, v, _, _ in layers], bad), ([("custom44", {"0": [], "1": "ab", "2": ""}), ("type200", {})], []))

    def test_a_layer_that_is_large(self):
        n = 200000
        data = struct.pack("<3i", 7767517, 3, 1) + 3 * (struct.pack("<5i", 0, 0, 0, -23300, n) + struct.pack("<%di" % n, *range(n)) + struct.pack("<i", -233))
        _, layers, bad = self.graph(data, "a.param.bin")
        self.assertEqual((bad, [len(v["params"]["0"]) for _, v, _, _ in layers]), ([], [n] * 3))

    def test_the_weights_are_bytes(self):
        r, n = opened(WEIGHTS, "ns+bytes:")
        self.assertEqual((number(r.store.node(n).value), r.store.node(n).span.length, records(r, n)), ({"nbytes": 1940}, 1940, []))
        with open(WEIGHTS, "rb") as f:
            self.assertEqual(read(r, WEIGHTS, "dat+slice:/?offset=4&length=8"), f.read()[4:12])

    def test_both_hosts(self):
        both(self, [], [TEXT, BINARY], whole=True)
        both(self, ["ns+bytes:"], [WEIGHTS])


if __name__ == "__main__":
    unittest.main()
