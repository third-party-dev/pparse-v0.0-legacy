"""Darknet: networks and their weights, against the current pparse."""

import os
import struct
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

NAMES = ("net", "conv", "conn")
CFG, WEIGHTS = ([os.path.join(FIXTURES, "darknet", n + e) for n in NAMES] for e in (".cfg", ".weights"))


class Darknet(Files):
    def one(self, data, name="a.cfg"):
        r, n = opened(self.file(data, name), "ns+darknet:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_networks_against_the_current_pparse(self):
        for path, old in zip(CFG, values(self, "darknet:DarknetCfg", *CFG)):
            r, n = opened(path, "ns+darknet:")
            self.assertEqual((number(r.store.node(n).value), errors(r, n)), ({"form": "network"}, []))
            self.assertEqual([(v["type"], v.get("index", -1), v["line"], v["options"]) for _, v, _, _ in records(r, n)], [(s["type"], s["index"], s["line"], s["options"]) for s in old["sections"]])

    def test_weights_against_the_current_pparse(self):
        for path, old in zip(WEIGHTS, values(self, "darknet:Darknet", *WEIGHTS)):
            r, n = opened(path, "ns+darknet:")
            head, h = number(r.store.node(n).value), old["header"]
            self.assertEqual(head, {"form": "weights", "version": "%d.%d.%d" % (h["major"], h["minor"], h["revision"]), "seen": h["seen"], "transpose": h["transpose"] is True})
            self.assertEqual([(k, s) for k, _, s, _ in records(r, n)], [("data", (old["data_start"], 4 * old["floats"]))])
            self.assertEqual(len(read(r, path, "ns+darknet:/data")), 4 * old["floats"])

    def test_the_text(self):
        _, found, bad = self.one("; first\r\n [ network ]\r\nwidth = 1 0\r\nwidth=3\r\nheight\r\nx=\r\n# no\r\n\r\n[CONV]\nfilters=2")
        net = {"name": "net", "type": "net", "line": 2, "options": {"width": "10", "height": None}, "again": [["width", "3"]], "dropped": ["x"]}
        self.assertEqual(([v for _, v, _, _ in found], bad), ([net, {"name": "0", "type": "convolutional", "index": 0, "line": 9, "options": {"filters": "2"}}], []))
        for data, code in (("[conv]\nx=1", "malformed"), ("x=1\n[net]", "malformed"), ("# nothing", "malformed"), ("[net]\n" + "x" * 300000, "malformed")):
            self.assertEqual(self.one(data)[2], [code])

    def test_every_cut(self):
        """Nothing in a network says that it ends: a shorter one has the same sections but for the last."""
        with open(CFG[0], "rb") as f:
            data = f.read()
        whole = self.one(data)[1]
        for n in range(60, len(data), 7):
            _, found, bad = self.one(data[:n])
            self.assertEqual((found[:-1], bad), (whole[: len(found) - 1], []))
        for n in range(0, 20):
            with open(WEIGHTS[0], "rb") as f:
                self.assertEqual(self.one(f.read()[:n], "a.weights")[2], ["truncated"])

    def test_headers(self):
        for version, width, turned in (((0, 1, 0), 4, False), ((0, 2, 0), 8, False), ((1, 0, 0), 8, False), ((1001, 0, 0), 4, True)):
            head, found, bad = self.one(struct.pack("<iii", *version) + (7).to_bytes(width, "little") + bytes(4), "a.weights")
            self.assertEqual((head["seen"], head["transpose"], found[0][2], bad), (7, turned, (12 + width, 4), []))
        self.assertEqual(self.one(struct.pack("<iii", 0, -1, 0) + bytes(8), "a.weights")[2], ["malformed"])

    def test_both_hosts(self):
        both(self, [], CFG + WEIGHTS, whole=True)


if __name__ == "__main__":
    unittest.main()
