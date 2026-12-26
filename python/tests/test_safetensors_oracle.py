"""The safetensors plugin (with the json plugin it asks for a child) through the Python host, against
the current pparse safetensors parser (read only, in its own process) on valid files.

Compared: header length, tensor names in header order, dtype, shape, data offsets, metadata.
Not compared: invalid files. The old parser records errors in its own way; the plugin's errors are
asserted in the Rust tests (pparse-host/tests/safetensors.rs).
"""

import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.test_loaders import TARGET
from thirdparty.pparse import cbor
from thirdparty.pparse.driver import DONE, Config, Driver
from thirdparty.pparse.loaders import PluginSet
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import ParserIdentity, Store

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OLD = os.path.abspath(os.path.join(ROOT, "..", "thirdparty_pparse", "src"))
LIB = lambda n: os.path.join(TARGET, "release", "libpparse_plugin_%s.so" % n)  # noqa: E731

OLD_SCRIPT = """
import json, sys
from thirdparty.pparse.view.safetensors import SafeTensors
v = SafeTensors().open_fpath(sys.argv[1])
names = v.tensor_names()
print(json.dumps({
    "header_length": v.header_length(),
    "names": names,
    "tensors": {n: [v.tensor(n).get_type(), v.tensor(n).get_shape(), v.tensor(n).get_offsets()] for n in names},
    "metadata": v.metadata(),
}))
"""


def old_parse(path):
    if not os.path.isdir(OLD):
        return None
    env = dict(os.environ, PYTHONPATH=OLD)
    try:
        r = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, path], capture_output=True, env=env, timeout=120, cwd=os.path.dirname(path))
    except (OSError, subprocess.TimeoutExpired):
        return None
    return json.loads(r.stdout) if r.returncode == 0 else None


def new_parse(path):
    plugins = PluginSet()
    plugins.add_native(LIB("json"))
    plugins.add_native(LIB("safetensors"))
    store, sources = Store(), SourceSet()
    sid = sources.add_file(store, path)
    d = Driver(store, plugins, sources, ScanPolicy(), Config())
    ident = ParserIdentity("safetensors", plugins.version("safetensors"), store.fixed_put(None))
    root = store.thunk_add(None, ident, None, cbor.Span(sid, 0, sources.length(sid)), True)
    assert d.load_all(root) == DONE
    value = dict(store.node(root).value.pairs)
    tensors, names, metadata = {}, [], {}
    for c in store.children(root):
        n = store.node(c)
        if n.kind == "tensor":
            v = dict(n.value.pairs)
            names.append(v["name"])
            tensors[v["name"]] = [v["dtype"], v["shape"], v["data_offsets"]]
            assert "error" not in v, v
            assert (n.span.offset, n.span.length) == (8 + value["header_length"] + v["data_offsets"][0], v["nbytes"])
        elif n.kind == "metadata":
            metadata = dict(n.value.pairs)
    return {"header_length": value["header_length"], "names": names, "tensors": tensors, "metadata": metadata}


def write(path, header, data):
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    pathlib.Path(path).write_bytes(struct.pack("<Q", len(h)) + h + bytes(data))


class Oracle(unittest.TestCase):
    def check(self, path):
        new = new_parse(path)
        old = old_parse(path)
        if old is None:
            self.skipTest("the old parser is not available")
        # The old parser lists the header's keys: same order, without __metadata__.
        self.assertEqual(new["names"], old["names"])
        self.assertEqual(new["tensors"], {k: v for k, v in old["tensors"].items()})
        self.assertEqual(new["header_length"], old["header_length"])
        self.assertEqual(new["metadata"], old["metadata"] or {})

    def test_fixtures(self):
        for name in ("model.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            with self.subTest(name):
                self.check(os.path.join(ROOT, "fixtures", name))

    def test_generated(self):
        header = {"__metadata__": {"format": "pt", "note": "café"}}
        off = 0
        for i, (dt, shape, size) in enumerate([("F32", [2, 3], 4), ("I64", [5], 8), ("BF16", [], 2), ("U8", [0], 1), ("F16", [4, 4], 2), ("BOOL", [7], 1)]):
            n = size
            for d in shape:
                n *= d
            header["t.%d" % i] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
            off += n
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "gen.safetensors")
            write(p, header, bytes(off))
            self.check(p)

    def test_many(self):
        header = {"w.%04d" % i: {"dtype": "U8", "shape": [3], "data_offsets": [3 * i, 3 * i + 3]} for i in range(150)}
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "many.safetensors")
            write(p, header, bytes(450))
            self.check(p)


if __name__ == "__main__":
    unittest.main()
