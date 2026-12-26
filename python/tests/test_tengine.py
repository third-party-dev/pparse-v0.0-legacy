"""Tengine: the tables of a model, against the current pparse."""

import os
import random
import struct
import unittest

from tests.old import number, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

MODEL = os.path.join(FIXTURES, "tengine", "tiny.tmfile")


class Tengine(Files):
    def test_against_the_current_pparse(self):
        (old,) = values(self, "tengine:Tengine", MODEL)
        r, n = opened(MODEL, "ns+tengine:")
        self.assertEqual(errors(r, n), [])
        head = number(r.store.node(n).value)
        self.assertEqual(head, {k: old[k] for k in ("version", "source_format", "sub_format", "model_name")})
        found = records(r, n)
        graphs = [(k, v, s, [f for f in found if f[1].get("subgraph") == i]) for i, (k, v, s, _) in enumerate(f for f in found if f[0] == "subgraph")]
        self.assertEqual(len(graphs), len(old["subgraphs"]))
        for (_, value, _, items), was in zip(graphs, old["subgraphs"]):
            self.assertEqual({k: v for k, v in value.items() if k != "sub_info"}, {k: was[k] for k in ("id", "name", "graph_layout", "model_layout", "inputs", "outputs")})
            nodes, tensors = ([i for i in items if i[0] == k] for k in ("node", "tensor"))
            self.assertEqual([(v["id"], v["name"], v["op"], v["type"], v["inputs"], v["outputs"], v["params"], s[0]) for _, v, s, _ in nodes],
                             [(v["id"], v["name"], v["op"], v["op_type"], v["inputs"], v["outputs"], v["params"], v["offset"]) for v in was["nodes"]])
            self.assertEqual([(v["id"], v["name"], v["data_type"], v["shape"], v["layout"], v["kind"], v.get("buffer")) for _, v, _, _ in tensors],
                             [(v["id"], v["name"], v["data_type"], v["shape"], v["layout"], v["kind"], v["buffer"]) for v in was["tensors"]])
            self.assertEqual([[tuple(q) for q in v["quantization"]] for _, v, _, _ in tensors], [[(q["zero_point"], q["scale"], q["width"]) for q in v["quant"]] for v in was["tensors"]])
            for _, v, s, _ in tensors:
                if "buffer" in v:
                    b = was["buffers"][v["buffer"]]
                    self.assertEqual(s, (b["offset"], b["size"]))
        self.assertEqual(read(r, MODEL, "ns+tengine:/weight"), open(MODEL, "rb").read()[12:16])

    def test_parameters_of_other_sizes(self):
        """A struct that is shorter is an older one; of a longer one only the numbers are known."""
        with open(MODEL, "rb") as f:
            data = bytearray(f.read())
        r, n = opened(MODEL, "ns+tengine:")
        relu = [s for k, v, s, _ in records(r, n)[1:] if v["name"] == "relu"][0][0]
        operator = struct.unpack_from("<I", data, relu + 12)[0]
        struct.pack_into("<I", data, operator + 8, operator - 8)
        r, n = opened(self.file(data, "a.tmfile"), "ns+tengine:")
        ((params,),) = [[v["params"]] for k, v, s, _ in records(r, n)[1:] if v["name"] == "relu"]
        self.assertEqual(len(params["raw_words"]), 2)

    def test_damaged(self):
        with open(MODEL, "rb") as f:
            data = f.read()
        rng = random.Random(1)
        for i in range(150):
            b = bytearray(data)
            at = rng.randrange(0, len(b) // 4) * 4
            struct.pack_into("<I", b, at, rng.choice((0, 1, len(b) - 2, 1 << 31, 0xFFFFFFFF, rng.randrange(len(b)))))
            r, n = opened(self.file(b, "a.tmfile"), "ns+tengine:")  # it ends
            self.assertTrue(set(c for c, _ in errors(r, n)) <= {"malformed", "truncated", "unsupported"})

    def test_both_hosts(self):
        both(self, [], [MODEL], whole=True)


if __name__ == "__main__":
    unittest.main()
