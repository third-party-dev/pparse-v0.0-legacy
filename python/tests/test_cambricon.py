"""Cambricon's offline models, both layouts: against the current pparse, and damaged files."""

import os
import struct
import unittest

from tests.old import asked
from tests.test_chips import Chips, data, put
from tests.test_exports import damage, there
from tests.test_formats import both

PATHS = there("cambricon", "text.cambricon", "binary.cambricon", "kernels.cambricon", "old.cambricon")
#: Public models of unknown licence that are not in the repository: a folder with SR_face_x3_530x530.cambricon and deepsort_4c4b_bgr_270_v140.cambricon.
SAMPLES = os.environ.get("PPARSE_CAMBRICON_SAMPLES")
OLD = """
def ask(p):
    from thirdparty.pparse.view.cambricon import Cambricon
    v = Cambricon(tolerant=False).open_fpath(p)._value()
    out = {k: x for k, x in v.items() if k not in ("functions", "segments", "rows", "blobs")}
    out["blobs"] = v.get("blobs")
    out["segments"] = [[s["index"], s["kind"], s["address"], s["offset"], s["nbytes"]] for s in v.get("segments", [])]
    out["functions"] = [dict({k: x for k, x in f.items() if k not in ("kernels", "described")},
                             kernels=[[k["name"], k["sections"], k["header_length"], k.get("core_version"), k.get("parallelism"), k.get("core_limit"), k.get("inst_data_split"), k["offset"], k["nbytes"]] for k in f["kernels"]])
                        for f in v.get("functions", [])]
    return out
"""


class Cambricon(Chips):
    def compare(self, path, old):
        root, parts = self.whole(path, "cambricon")
        if old["variant"] == "text":
            self.assertEqual(root, {k: old[k] for k in ("variant", "version", "table", "end")}, path)
            self.assertEqual([v for k, v, _, _ in parts if k == "blob"], old["blobs"], path)
            self.assertEqual([[v["index"], v["kind"], v["address"], *s] for k, v, s, _ in parts if k == "segment"], old["segments"], path)
            return
        self.assertEqual(root, {k: old[k] for k in root}, path)
        self.assertEqual(sorted(root), sorted(k for k in old if k not in ("functions", "segments", "blobs")), path)
        functions = []
        for kind, v, span, kids in parts:
            f = dict(v, offset=span[0], nbytes=span[1])
            f["kernels"] = [[x["name"], x["sections"], x["header_length"], x["core_version"], x["parallelism"], x["core_limit"], x["inst_data_split"], *s] for k, x, s, _ in kids if k == "kernel"]
            graph = f["kind"] == "graph"
            for io in ("inputs", "outputs"):
                f[io] = [x for k, x, _, _ in kids if k == io[:-1]] if graph else None
            if not graph:
                f["name"] = ""
            functions.append(f)
        for f in old["functions"]:
            for t in (f["inputs"] or []) + (f["outputs"] or []):
                if t["quantize_scale"] is not None:
                    t["quantize_scale"] = struct.unpack("<f", struct.pack("<f", t["quantize_scale"]))[0]
        self.assertEqual(functions, old["functions"], path)

    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            self.compare(path, old)

    @unittest.skipIf(SAMPLES is None, "PPARSE_CAMBRICON_SAMPLES: a folder of the public models")
    def test_public_models(self):
        paths = [os.path.join(SAMPLES, n) for n in ("SR_face_x3_530x530.cambricon", "deepsort_4c4b_bgr_270_v140.cambricon")]
        for path, old in zip(paths, asked(self, OLD, *paths)):
            self.compare(path, old)

    def test_damaged(self):
        for path in PATHS:
            damage(self, path, "ns+cambricon:", 3)
        b = data(PATHS[1])
        self.assertEqual(self.message(put(b, 8, 0), "cambricon"), "the number of functions is not right")
        self.assertEqual(self.message(put(b, 12, 2000), "cambricon"), "the name of the model is too long")
        self.assertEqual(self.message(put(b, 0x424, 8, "<Q"), "cambricon"), "a function overlaps the table or the function before it")
        self.assertEqual(self.message(put(b, 0x400, 11), "cambricon"), "the model level and the kind of a function do not agree")
        self.assertEqual(self.message(b[:-1], "cambricon", "truncated"), "the file ends before what the model says")
        first = struct.unpack_from("<Q", b, 0x424)[0]
        self.assertEqual(self.message(put(b, first + 8, 3, "<Q"), "cambricon"), "a graph does not have the size that the table says")
        t = data(PATHS[0])
        self.assertEqual(self.message(put(t, 0x99, 2), "cambricon"), "there is no description of the input or of the output")
        self.assertEqual(self.message(t[:200], "cambricon", "truncated"), "the file ends before what the model says")
        self.assertEqual(self.message(b"\x7fELF" + bytes(60), "cambricon"), "it does not begin as a Cambricon model")

    def test_both_hosts(self):
        both(self, ["ns+cambricon:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
