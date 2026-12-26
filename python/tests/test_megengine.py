"""MegEngine: what is around the flatbuffers, against the current pparse."""

import os
import struct
import unittest

from tests.old import number, plain, records, values
from tests.test_formats import both, errors, opened, read
from tests.test_ncnn import Files
from tests.test_truncation import FIXTURES

TINY, TESTS, PACKED = PATHS = [os.path.join(FIXTURES, "megengine", n) for n in ("tiny.mge", "with_data.mge", "tiny_packed.mge")]


class MegEngine(Files):
    def model(self, r, n):
        inner = r.store.children(r.store.children(n)[0])[0]
        self.assertEqual(errors(r, inner), [])
        return plain(r, r.store.children(inner)[0])

    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, values(self, "megengine:MegEngine", *PATHS)):
            r, n = opened(path, "ns+megengine:")
            head, found = number(r.store.node(n).value), records(r, n)
            self.assertEqual((head["form"], head.get("test_cases"), found[0][2]), ({"fbs-v2": "graph"}.get(old["format"], old["format"]), old["test_cases"], (old["buffer_offset"], old["buffer_length"])))
            self.assertEqual([(k, s) for k, _, s, _ in found[1:]], [("tests", (o["offset"], 8)) for o in old["regions"]])
            new, was = self.model(r, n), old["model"]["root_table"]
            if head["form"] == "graph":
                self.assertEqual([(o["type"], o.get("inputs", []), o["outputs"], o.get("param", {})) for o in new["oprs"]], [(o["type"], o.get("inputs", []), o["outputs"], (o.get("param_type") or {})) for o in was["oprs"]])
                self.assertEqual([t["name"] for t in new["middle_tensors"]], [t["name"] for t in was["middle_tensors"]])
                self.assertEqual(new["oprs"][2]["additional_params"], [{"mode": 21}])

    def test_the_packed_model(self):
        r, n = opened(PACKED, "ns+megengine:")
        model = self.model(r, n)["models"][0]
        self.assertEqual(model["header"], {"name": "m", "model_decryption_method": "NONE"})
        with open(TINY, "rb") as f:
            self.assertEqual(read(r, PACKED, "ns+megengine:/model#ns+megengine-pack:/models/0/data/data"), f.read())

    def test_older_files_and_damaged_ones(self):
        for start in (b"MGBS" + bytes(4), b"MGBC" + bytes(12)):
            data = start + struct.pack("<Q", 8) + b"\1" * 8 + struct.pack("<I", 4) + b"graf"
            r, n = opened(self.file(data, "a.mge"), "ns+megengine:")
            at = len(start) + 8
            self.assertEqual((number(r.store.node(n).value), [(k, s) for k, _, s, _ in records(r, n)], errors(r, n)), ({"form": "old"}, [("tensors", (at, 8)), ("graph", (at + 12, 4))], []))
            r, n = opened(self.file(data[:-1], "a.mge"), "ns+megengine:")
            self.assertEqual([c for c, _ in errors(r, n)], ["truncated"])
        for data, code in ((b"what is this file", "malformed"), (b"MGBS" + bytes(4) + b"\xff" * 8, "truncated"), (b"packed_model", "truncated"), (b"\xff\xff\0\0\0\0\0\0mgv2", "truncated")):
            r, n = opened(self.file(data, "a.mge"), "ns+megengine:")
            self.assertEqual([c for c, _ in errors(r, n)], [code])

    def test_both_hosts(self):
        both(self, [], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
