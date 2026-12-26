"""TensorFlow's tables and checkpoints: what TensorFlow wrote (the current pparse's fixtures, read only) and tables made here."""

import json
import os
import struct
import sys
import tempfile
import unittest

from tests.test_formats import both, nodes, opened, read
from tests.test_truncation import FIXTURES

sys.path.insert(0, os.path.join(FIXTURES, "generators"))
import tf_table as gen  # noqa: E402

DATA = os.path.abspath(os.path.join(FIXTURES, "..", "..", "thirdparty_pparse", "tests", "data", "tf"))


def fixture(name):
    return os.path.join(FIXTURES, name)


class Tables(unittest.TestCase):
    def test_a_checkpoint_in_two_files(self):
        r, root = opened(fixture("bundle.index"), "ns+tf_table:/")
        self.assertEqual(dict(r.store.node(root).value.pairs), {"format": "bundle", "shards": 2, "byte_order": "little", "producer": 1, "min_consumer": 0})
        model = gen.model()
        got = nodes(r, root, "tensor")
        self.assertEqual([v["name"] for v, _ in got], sorted(model))
        dtypes = {1: "F32", 19: "F16", 9: "I64", 3: "I32"}
        for v, errors in got:
            kind, shape, raw = model[v["name"]]
            self.assertEqual((v["dtype"], v["type"], v["shape"], errors), (dtypes[kind], kind, shape, []))
            self.assertEqual(read(r, fixture("bundle.index"), "ns+tf_table:/" + v["name"].replace("/", "%2F")), raw)

    def test_partitioned_tensors(self):
        r, root = opened(fixture("sliced.index"), "ns+tf_table:/")
        (one, _), (two, _) = nodes(r, root, "slice")
        self.assertEqual((one["tensor"], one["extents"], one["shape"], one["offset"], one["length"]), ("split", [[0, 2], [0, None]], [2, 2], 0, 16))
        self.assertEqual((one["name"], two["name"]), ("split 0,2:-", "split 2,2:-"))
        self.assertEqual((two["extents"], two["offset"]), ([[2, 2], [0, None]], 16))
        ((v, errors),) = nodes(r, root, "tensor")
        self.assertEqual((v["name"], v["dtype"], v["shape"], v["slices"], errors), ("split", "I32", [4, 2], [[[0, 2], [0, None]], [[2, 2], [0, None]]], []))

    def test_a_checkpoint_in_one_file(self):
        r, root = opened(fixture("sliced.ckpt"), "ns+tf_table:/")
        ((v, _),) = nodes(r, root, "tensor")
        self.assertEqual((v["name"], v["dtype"], v["shape"], len(v["slices"])), ("split", "I32", [4, 2], 2))
        found = [n for n in r.store.children(root) if r.store.kind_of(n) == "slice"]
        self.assertEqual([r.driver.read_range(r.store.node(n).span) for n in found], [bytes([0, 1, 2, 3]), bytes([4, 5, 6, 7])])
        self.assertEqual([v["encoding"] for v, _ in nodes(r, root, "slice")], ["varint", "varint"])

    def test_any_table(self):
        r, root = opened(fixture("plain.sst"), "ns+tf_table:/")
        rows = {"key %03d" % i: b"value %d " % i * (i % 7) for i in range(90) if i // 20 != 2}
        self.assertEqual([v["name"] for v, _ in nodes(r, root, "entry")], list(rows))
        for name in ("key 000", "key 031", "key 089"):
            self.assertEqual(read(r, fixture("plain.sst"), "ns+tf_table:/" + name.replace(" ", "%20")), rows[name])
        ((_, errors),) = nodes(r, root, "block")
        self.assertEqual(errors, [("malformed", "the block does not have the checksum that is stored with it")])

    @unittest.skipUnless(os.path.isdir(DATA), "needs the current pparse's fixtures")
    def test_what_tensorflow_wrote(self):
        names = {"kernel": "w/.ATTRIBUTES/VARIABLE_VALUE", "offset": "offsets/0/.ATTRIBUTES/VARIABLE_VALUE"}
        for name, oracle in (("saver/model.ckpt.index", "saver"), ("saved/variables/variables.index", "saved")):
            with open(os.path.join(DATA, oracle + ".oracle.json")) as f:
                want = json.load(f)["variables"]
            path = os.path.join(DATA, name)
            r, root = opened(path, "ns+tf_table:/")
            got = {v["name"]: v["dtype"] for v, _ in nodes(r, root, "tensor")}
            for k, values in want.items():
                with self.subTest(file=name, tensor=k):
                    k = names.get(k, k)
                    raw = read(r, path, "ns+tf_table:/" + k.replace("/", "%2F"))
                    code = {"F32": "f", "I32": "i", "I64": "q"}[got[k]]
                    self.assertEqual(list(struct.unpack("<%d%s" % (len(values), code), raw)), [float(v) for v in values])

    def test_both_hosts(self):
        both(self, ["ns+tf_table:/"], [fixture(n) for n in ("bundle.index", "sliced.index", "sliced.ckpt", "plain.sst")], whole=True)
        both(self, ["ns+tf_table:/layer_7%2Fkernel"], [fixture("bundle.index")])

    def test_damage(self):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for label, data in {
                "size.index": gen.table([(b"", gen.field(1, 1)), (b"w", gen.field(1, 1) + gen.field(2, gen.shape([2])) + gen.field(5, 9))]),
                "shard.index": gen.table([(b"", gen.field(1, 1)), (b"w", gen.field(1, 1) + gen.field(3, 4) + gen.field(5, 4))]),
                "entry.index": gen.table([(b"", gen.field(1, 1)), (b"w", b"\xff\xff")]),
                "index.index": gen.table([(b"a", b"b")])[:-60] + b"\0" + gen.table([(b"a", b"b")])[-59:],
                "none.index": gen.table([]),
            }.items():
                files.append(os.path.join(d, label))
                with open(files[-1], "wb") as f:
                    f.write(data)
            both(self, ["ns+tf_table:/"], files, whole=True)
            errors = {os.path.basename(p): [e[1] for _, es in nodes(*opened(p, "ns+tf_table:/"), None) for e in es] for p in files}
            self.assertEqual(errors["size.index"], ["the length of the data does not fit the shape and the type"])
            self.assertEqual(errors["shard.index"], ["the data is in a file that the checkpoint does not have"])
            self.assertEqual(errors["entry.index"], ["this is no entry of a checkpoint"])
            self.assertEqual(errors["none.index"], [])


if __name__ == "__main__":
    unittest.main()
