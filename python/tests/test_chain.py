"""weights.tar.gz -> gzip -> deflate -> tar -> model.safetensors -> tensors, on the Python host (the Rust
host's dump of the same chain is compared byte for byte in test_two_host.py), with the names of the
levels and the truncated chains.

Sources: the file is ``file:///...weights.tar.gz``; the gzip payload is derived from the slice after the 10-byte
header, so the store records its source as ``<file>#dat+slice:/?offset=10&length=177#dat+gzip:/``. A user writes the
shorter unipath of each level, ``<file>#dat+gzip:/#ns+tar:/model.safetensors`` (spec/unipath.md), which is resolved
on demand and leads to the same nodes.
"""

import os
import unittest

from tests.test_truncation import FIXTURES, PLUGINS, parse, registry  # noqa: F401  (the registry builds the plugin directory)
from thirdparty.pparse import cbor
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store
from thirdparty.pparse.unipath import Resolver
import tempfile


def open_chain(data):
    reg = registry()
    plugins, failed = reg.plugin_set()
    assert not failed, failed
    scanner = reg.scanner()
    store, sources = Store(), SourceSet()
    tmp = tempfile.TemporaryDirectory(prefix="chain-")
    unittest.addModuleCleanup(tmp.cleanup)
    path = os.path.join(tmp.name, "weights.tar.gz")
    with open(path, "wb") as f:
        f.write(data)
    src = sources.add_file(store, path)
    driver = Driver(store, plugins, sources, ScanPolicy(), Config())
    root, state = scanner.open(driver, scanner.match_for("gzip"), cbor.Span(src, 0, len(data)), lambda _: None)
    return store, root, path


def walk(store, n, out, depth=0):
    v = store.node(n)
    out.append((depth, v.kind, v))
    for c in store.children(n):
        walk(store, c, out, depth + 1)
    return out


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(__file__), "..", "..", "rust", "target", "release", "libpparse_plugin_tar.so")), "needs the release plugins")
class Chain(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(FIXTURES, "weights.tar.gz"), "rb") as f:
            self.data = f.read()

    def test_levels_and_names(self):
        store, root, path = open_chain(self.data)
        nodes = walk(store, root, [])
        kinds = [(d, k) for d, k, _ in nodes[:6]]
        self.assertEqual(kinds, [(0, "node"), (1, "stream"), (2, "data"), (3, "node"), (4, "entry"), (5, "node")])
        parsers = [v.parser.id for _, _, v in nodes[:6]]
        self.assertEqual(parsers, ["gzip", "gzip", "gzip", "tar", "tar", "safetensors"])
        entry = nodes[4][2]
        self.assertEqual(dict(entry.value.pairs)["name"], "model.safetensors")
        urls = sorted(s.unipath for s in store.sources.values()) if hasattr(store, "sources") else []
        base = "file://" + path
        self.assertIn(base, urls)
        self.assertIn(base + "#dat+slice:/?offset=10&length=%d#dat+gzip:/" % (len(self.data) - 10), urls)
        self.assertEqual(dict(nodes[5][2].value.pairs)["tensor_count"], 2)
        tensors = [v for _, k, v in nodes if k == "tensor"]
        self.assertEqual(len(tensors), 2)

    def test_the_unipath_of_every_level_leads_to_its_node(self):
        store, root, path = open_chain(self.data)
        want = {}
        for _, kind, v in walk(store, root, []):
            want.setdefault(kind if kind != "node" else v.parser.id, v)
        plugins, _ = registry().plugin_set()
        for unipath, level in (
            ("", "gzip"),
            ("#dat+gzip:/", "data"),
            ("#dat+gzip:/#ns+tar:/", "tar"),
            ("#dat+gzip:/#ns+tar:/model.safetensors", "entry"),
            ("#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/", "safetensors"),
            ("#dat+gzip:/#ns+tar:/model.safetensors#ns+safetensors:/a", "tensor"),
        ):
            with self.subTest(unipath):
                st, sources = Store(), SourceSet()
                driver = Driver(st, plugins, sources, ScanPolicy(), Config())

                def open_file(p):
                    sid = sources.add_file(st, p)
                    return sid, sources.length(sid)

                got = st.node(Resolver(driver, open_file).node("file://" + path + unipath))
                w = want[level]
                self.assertEqual((got.kind, got.span, got.value, got.parser), (w.kind, w.span, w.value, w.parser))

    def test_truncated_chains_keep_everything_before_the_cut(self):
        counts = []
        for cut in (5, 12, 40, 120, 160, len(self.data) - 5, len(self.data)):
            store, root, _ = open_chain(self.data[:cut])
            nodes = walk(store, root, [])
            counts.append(len(nodes))
            self.assertGreaterEqual(len(nodes), 1)
        self.assertEqual(counts, sorted(counts), "a longer prefix must not have fewer nodes: %s" % counts)


if __name__ == "__main__":
    unittest.main()
