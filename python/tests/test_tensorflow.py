"""TensorFlow graphs with the profiles of the protobuf plugin: the nodes that TensorFlow read from the same files
(tests/data/tf in the current pparse has the files and what it read; the files are copied to fixtures/)."""

import json
import os
import unittest

from tests.test_formats import both, errors, opened, read
from tests.test_truncation import FIXTURES

ORACLES = os.path.join(FIXTURES, "..", "..", "thirdparty_pparse", "tests", "data", "tf")
FILES = {"frozen.pb": ("tf-graph", "frozen", "/node"), "model.ckpt.meta": ("tf-meta-graph", "saver", "/graph_def/node"), "saved_model.pb": ("tf-saved-model", "saved", "/meta_graphs/0/graph_def/node")}


def plain(r, n):
    """A message as Python data: fields by name, maps as lists of pairs."""
    r.driver.load_all(n)
    kind, v = r.store.kind_of(n), r.store.node(n).value
    kids = r.store.children(n)
    if kind == "object":
        return {r.store.node(m).value: plain(r, r.store.children(m)[0]) for m in kids}
    return [plain(r, c) for c in kids] if kind == "array" else v


class TensorFlow(unittest.TestCase):
    def test_nodes(self):
        for name, (format, oracle, at) in FILES.items():
            with self.subTest(name), open(os.path.join(ORACLES, oracle + ".oracle.json")) as f:
                want = json.load(f)["nodes"]
                r, n = opened(os.path.join(FIXTURES, name), "ns+%s:%s" % (format, at))
                self.assertEqual(errors(r, n), [])
                self.assertEqual([[x["name"], x["op"], x.get("input", [])] for x in plain(r, n)], want)

    def test_bytes_of_a_constant(self):
        import struct

        path = os.path.join(FIXTURES, "frozen.pb")
        part = "ns+tf-graph:/node/1/attr/1/value/tensor/tensor_content"
        r, _ = opened(path, part)
        self.assertEqual(struct.unpack("<12f", read(r, path, part)), tuple(i / 8 for i in range(12)))

    def test_both_hosts(self):
        files = [os.path.join(FIXTURES, n) for n in FILES]
        both(self, ["ns+tf-graph:/node/3"], files[:1], whole=True)
        both(self, ["ns+tf-meta-graph:/graph_def/versions"], files[1:2], whole=True)
        both(self, ["ns+tf-saved-model:/meta_graphs/0/signature_def"], files[2:], whole=True)
