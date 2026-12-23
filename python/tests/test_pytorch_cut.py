"""Legacy torch.save streams and cut checkpoints.

Oracle: files written by torch itself (the samples of the current pparse, read only), each with a list of its
tensors: dtype, shape and the sha256 of the elements. Cut files are compared with the whole file: every tensor
that is still all there is the same, the others say that the file was cut."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest

from tests.test_identify import open_file
from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES, registry
from thirdparty.pparse import cbor

SAMPLES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "thirdparty_pparse", "tests", "data", "pytorch"))
WHOLE = ["views.pt", "views_legacy.pt", "module.pt", "module_legacy.pt", "checkpoint.pt", "checkpoint_p4.pt", "dtypes.pt"]
CUT = ["views_legacy.pt", "module_legacy.pt", "views.pt", "checkpoint.pt"]


def value(v):
    if isinstance(v, cbor.PairMap):
        return {k: value(x) for k, x in v.pairs}
    return [value(x) for x in v] if isinstance(v, (list, tuple)) else v


def tensors(store, root):
    out = {}
    for c in store.children(root):
        v = store.node(c)
        if v.kind == "tensor":
            t = value(v.value)
            out[t["name"]] = (t, v.span, [e.code for _, e in store.errors(c)] if store.errors(c) else [])
    return out


def elements(data, t, span):
    """The elements in order, through the stride."""
    raw, size, shape = data[span.offset : span.offset + span.length], t["itemsize"], t["shape"]
    offsets = [0]
    for d, s in zip(shape, t.get("stride") or []):
        offsets = [o + i * s for o in offsets for i in range(d)]
    return b"".join(raw[o * size : (o + 1) * size] for o in offsets)


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_zip.so")), "needs the release plugins")
class CutAndLegacy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry()
        from tests.test_truncation import _REG

        cls.plugins = _REG["d"]
        cls.tmp = tempfile.mkdtemp(prefix="pparse-cut-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def open(self, data, name="x.pt"):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return open_file(self.plugins, path)

    def test_the_tensors_are_those_torch_saved(self):
        if not os.path.isdir(SAMPLES):
            self.skipTest("no samples")
        for name in WHOLE:
            with open(os.path.join(SAMPLES, name), "rb") as f:
                data = f.read()
            with open(os.path.join(SAMPLES, name + ".oracle.json")) as f:
                want = json.load(f)["tensors"]
            store, root = self.open(data)
            self.assertEqual(store.node(root).parser.id, "pytorch")
            self.assertFalse(store.node(root).failed, name)
            got = tensors(store, root)
            for key, w in want.items():
                with self.subTest(name + " " + key):
                    t, span, errors = got[key]
                    self.assertEqual((t["dtype"], t["shape"], errors), (w["dtype"], w["shape"], []))
                    if key != "conj":  # stored as it is, with a flag to conjugate it
                        self.assertEqual(hashlib.sha256(elements(data, t, span)).hexdigest(), w["sha256"])
            if "legacy" in name:
                self.assertEqual([store.node(c).kind for c in store.children(root)][:5], ["magic_number", "protocol_version", "sys_info", "saved_object", "storage_keys"])

    def test_a_cut_file_has_what_is_there(self):
        files = [os.path.join(FIXTURES, f) for f in ("torch.pt", "torch-sd.pt", "torch-legacy.pt")] + [os.path.join(SAMPLES, f) for f in CUT if os.path.isdir(SAMPLES)]
        for path in files:
            with open(path, "rb") as f:
                data = f.read()
            store, root = self.open(data)
            whole = tensors(store, root)
            self.assertTrue(whole)
            spans = [t[1] for t in whole.values()]
            # Every place where something ends, and some in between.
            last = max(s.offset + s.length for s in spans)
            cuts = {s.offset + d for s in spans for d in (-1, 0, 1)} | {s.offset + s.length + d for s in spans for d in (-1, 0, 1)} | set(range(64, len(data), max(1, len(data) // 40)))
            read = 0
            for n in sorted(c for c in cuts if 64 <= c < len(data)):
                with self.subTest("%s cut at %d" % (os.path.basename(path), n)):
                    store, root = self.open(data[:n])
                    self.assertEqual(store.node(root).parser.id, "pytorch")
                    got = tensors(store, root)
                    self.assertIn(len(got), (0, len(whole)), "all the names, or no object")
                    if n < last:
                        self.assertTrue(store.node(root).failed)
                    for key, (t, span, errors) in got.items():
                        w = whole[key][1]
                        if span is None:
                            self.assertEqual(errors, ["truncated"])
                        else:
                            self.assertEqual((span, errors), (w, []))
                        # A stored entry that ends in the cut part still counts: its bytes are there.
                        self.assertEqual(span is not None, w.offset + w.length <= n, key)
                        read += span is not None
            if len(whole) > 1:
                self.assertGreater(read, 0, path)


if __name__ == "__main__":
    unittest.main()
