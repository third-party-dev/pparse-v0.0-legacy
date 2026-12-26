"""Core ML: models, the manifest of a package and the file with its weights, against the current pparse (read only, in its own process)."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.test_formats import both, errors, nodes, opened, read
from tests.test_tflite import OLD
from tests.test_truncation import FIXTURES

HERE = os.path.join(FIXTURES, "coreml")
MODEL = "program.mlpackage/Data/com.apple.CoreML/"
OLD_SCRIPT = """
import json, sys
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.coreml import CoreMl
def plain(x):
    x = x.value if isinstance(x, pparse.Node) else x
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, list):
        x = [plain(v) for v in x]
        return [n for v in x for n in v] if x and all(isinstance(v, list) for v in x) else x
    return x.hex() if isinstance(x, bytes) else x
out = []
for p in sys.argv[1:]:
    v = CoreMl(tolerant=False).open_fpath(p).root_node().value
    out.append(plain(v))
print(json.dumps(out))
"""


def plain(r, n):
    v, kids = r.store.node(n), r.store.children(n)
    if v.kind == "object":
        return {r.store.node(m).value: plain(r, r.store.children(m)[0]) for m in kids}
    if v.kind == "array":
        return [plain(r, c) for c in kids]
    if v.kind == "vector":
        return [x.value if hasattr(x, "bits") else x for x in v.value]
    return v.value.hex() if isinstance(v.value, bytes) else v.value.value if hasattr(v.value, "bits") else v.value


class CoreMl(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def file(self, data):
        path = os.path.join(self.dir, "weight.bin")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_against_the_current_pparse(self):
        paths = [os.path.join(HERE, n) for n in ("network.mlmodel", MODEL + "model.mlmodel", MODEL + "weights/weight.bin")]
        old = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, *paths], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=OLD))
        if old.returncode:
            self.skipTest("the current pparse cannot run here: " + old.stderr.strip().split("\n")[-1])
        *models, weights = json.loads(old.stdout)
        for path, want in zip(paths, models):
            r, root = opened(path, "ns+coreml:")
            self.assertEqual(errors(r, root), [])
            self.assertEqual(plain(r, r.store.children(root)[0]), want["model"])
        r, root = opened(paths[2], "ns+mil-blob:")
        blobs = [(r.store.node(n).span, dict(r.store.node(n).value.pairs)) for n in r.store.children(root)]
        self.assertEqual([(int(v["name"]), v["mil_type"], v["nbytes"], s.offset, s.length, v["padding_bits"]) for s, v in blobs],
                         [(b["metadata_offset"], b["dtype"], b["size"], b["offset"], b["size"], b["padding_bits"]) for b in weights["blobs"]])
        self.assertEqual([read(r, paths[2], "ns+mil-blob:/%s" % v["name"]).hex() for _, v in blobs], [b["data"] for b in weights["blobs"]])
        both(self, [], [*paths, os.path.join(HERE, "program.mlpackage", "Manifest.json")], whole=True)

    def test_damaged_blobs(self):
        with open(os.path.join(HERE, MODEL, "weights", "weight.bin"), "rb") as f:
            raw = f.read()
        for at, form, v, code in ((0, "<I", 1 << 30, "unsupported"), (4, "<I", 3, "unsupported"), (64, "<I", 0, "malformed"), (72, "<Q", 1 << 40, "truncated"), (72, "<Q", 1 << 62, "malformed"), (80, "<Q", 0, "malformed"), (0, "<I", 3, "truncated"), (68, "<I", 99, None)):
            data = bytearray(raw)
            struct.pack_into(form, data, at, v)
            r, root = opened(self.file(data), "ns+mil-blob:")
            self.assertEqual([c for c, _ in errors(r, root)], [code] if code else [], (at, v))
        self.assertNotIn("dtype", nodes(r, root, "tensor")[0][0])

    def test_json_that_is_a_format(self):
        from thirdparty.pparse.scanner import Scanner  # noqa: F401

        path = shutil.copy(os.path.join(HERE, "program.mlpackage", "Manifest.json"), self.dir)
        for part in ("ns+json:", "ns+mlpackage:"):
            r, n = opened(path, part + "/itemInfoEntries/A/path")
            self.assertEqual(r.store.node(n).value, "com.apple.CoreML/model.mlmodel")


if __name__ == "__main__":
    unittest.main()
