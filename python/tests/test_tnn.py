"""TNN: the graph and the weights, against the current pparse."""

import os
import struct
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

GRAPH, WEIGHTS = (os.path.join(FIXTURES, "tnn", "packed." + n) for n in ("tnnproto", "tnnmodel"))
V1, V2 = 0xFABC0002, 0xFABC0004


def text(s):
    return struct.pack("<i", len(s)) + s.encode()


class Tnn(Files):
    def one(self, data, name="a.tnnmodel"):
        r, n = opened(self.file(data, name), "ns+tnn:")
        return number(r.store.node(n).value), records(r, n), [c for c, _ in errors(r, n)]

    def test_the_graph_against_the_current_pparse(self):
        (old,) = values(self, "tnn:Tnn", GRAPH)
        r, n = opened(GRAPH, "ns+tnn:")
        head = number(r.store.node(n).value)
        self.assertEqual(errors(r, n), [])
        self.assertEqual([(i["name"], i["shape"], i["dtype"]) for i in head["inputs"]], [(i["name"], i["shape"], i["type"]) for i in old["inputs"]])
        for key in ("version", "blob_count", "blobs", "outputs", "layer_count"):
            self.assertEqual(head[key], old[key])
        self.assertEqual([dict(v, offset=s[0]) for _, v, s, _ in records(r, n)], [{k: v[k] for k in ("type", "name", "inputs", "outputs", "params", "offset")} for v in old["layers"]])

    def test_the_weights_against_the_current_pparse(self):
        (old,) = values(self, "tnn:Tnn", WEIGHTS)
        r, n = opened(WEIGHTS, "ns+tnn:")
        self.assertEqual(errors(r, n), [])

        def tensors(new, was, layer=None):
            self.assertEqual([(v["name"], v.get("layer")) for _, v, _, _ in new], [((layer + "." if layer else "") + b["name"], layer) for b in was])
            self.assertEqual([(v.get("part", v["name"]), v["dtype"], v.get("shape"), s) for k, v, s, _ in new], [(b["name"], b["type"], b["shape"], (b["offset"], b["nbytes"])) for b in was])

        found = records(r, n)
        resources = [f for f in found if f[0] == "resource"]
        self.assertEqual([{k: v[k] for k in ("type", "type_id", "name", "fields")} for _, v, _, _ in resources], [{k: v[k] for k in ("type", "type_id", "name", "fields")} for v in old["resources"]])
        for new, was in zip(resources, old["resources"]):
            tensors([f for f in found if f[0] == "tensor" and f[1].get("layer") == was["name"]], was["buffers"], was["name"])
        tensors([f for f in found if f[0] == "tensor" and "layer" not in f[1]], old["constants"])
        self.assertEqual(read(r, WEIGHTS, "ns+tnn:/l0.filter").hex(), old["resources"][0]["buffers"][0]["data"])

    def test_the_first_graphs(self):
        head, layers, bad = self.one('"1 2 1 ,"\n"a 1 3 : b 4 ,"\n" a b ,"\n"b ,"\n" 1 ,"\n"ReLU r 1 1 a b ,"\n"More m 0 0 ,"\n', "a.tnnproto")
        self.assertEqual((head["version"], head["inputs"], bad), (0, [{"name": "a", "shape": [1, 3], "dtype": "F32"}, {"name": "b", "shape": [4], "dtype": "F32"}], []))
        self.assertEqual([v["name"] for _, v, _, _ in layers], ["r", "m"])  # the number of layers does not matter

    def test_damaged_graphs(self):
        whole = '"1 2 1 4206624772 ,""a 1 3 0 ,""a ,""a ,""1 ,"'
        self.assertEqual(self.one(whole + '"R r 0 0 ,"', "a.tnnproto")[2], [])
        for data in (whole.replace("a 1 3 0", "a 2 3 0"), whole.replace("a 1 3 0", "a x"), whole.replace("1 ,", "z ,"), whole + '"R r 0 ,"', whole + '"R r 2 0 a ,"', whole + '"R r -1 0 a ,"', whole.replace("4772", "4771")):
            with self.subTest(data):
                self.assertEqual(self.one(data, "a.tnnproto")[2], ["malformed"])
        self.assertEqual(self.one(whole + '"R r 0 0', "a.tnnproto")[2], ["truncated"])

    def test_the_first_weights(self):
        tensor = struct.pack("<Iii", V1, 0, 8) + bytes(8)
        resource = struct.pack("<i", 1) + text("Add") + text("x") + tensor
        for start, version in ((struct.pack("<I", 1), 0), (struct.pack("<II", V1, 1 | 1 << 29), 1)):
            head, found, bad = self.one(start + resource)
            self.assertEqual((head["version"], head["resource_count"], bad), (version, 1, []))
            self.assertEqual(found[1:], [("tensor", {"name": "x.element", "layer": "x", "part": "element", "dtype": "F32", "nbytes": 8}, (len(start) + 4 + 7 + 5 + 12, 8), [])])

    def test_the_scale_after_a_zero_point(self):
        t = lambda kind, n: struct.pack("<Iii", V1, kind, n) + bytes(n)  # noqa: E731
        head, found, bad = self.one(struct.pack("<IIi", V1, 1, 1) + text("QuantizedConvolution") + text("c") + text("c") + struct.pack("<i", 0) + t(2, 4) + t(2, 1) + t(0, 4))
        self.assertEqual(([v["part"] for _, v, _, _ in found[1:]], bad), (["filter", "zero_point", "scale"], []))

    def test_what_is_not_known_stays_one_node(self):
        first = struct.pack("<IIi", V1, 2, 1) + text("Add") + text("x") + struct.pack("<Iii", V1, 0, 4) + bytes(4)
        for more, code in ((struct.pack("<i", 9) + text("Mystery") + text("m") + bytes(40), "unsupported"), (struct.pack("<i", 9) + text("Add") + text("m") + bytes(40), "malformed")):
            _, found, bad = self.one(first + more)
            self.assertEqual(([(k, s) for k, _, s, _ in found][2:], bad), ([("rest", (len(first), len(more)))], [code]))
        self.assertEqual(self.one(struct.pack("<II", V1, 0) + b"what is this")[2], ["malformed"])
        self.assertEqual(self.one(struct.pack("<II", V1, 20000))[2], ["malformed"])

    def test_both_hosts(self):
        both(self, [], [GRAPH, WEIGHTS], whole=True)


if __name__ == "__main__":
    unittest.main()
