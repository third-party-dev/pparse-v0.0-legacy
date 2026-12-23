"""The truncation suite on the Python host (see rust/pparse-host/tests/truncation.rs for the rules):
every parser on every prefix of every fixture (a sample plus every structure boundary for big ones),
prefix stable, exactly positioned, monotone, and free of crashes. Native plugins from the release build.

Adding a fixture is one line in ``CASES``: (parser, fixture, every-prefix limit, boundary step).
"""

import os
import unittest

import shutil
import tempfile

from tests.test_loaders import TARGET
from thirdparty.pparse import cbor
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import DONE, Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fixtures")

CASES = [
    ("json", "mixed.json", 4096, 0),
    ("json", "duplicates.json", 4096, 0),
    ("json", "nested.json", 4096, 0),
    ("safetensors", "model.safetensors", 4096, 0),
    ("gzip", "single.gz", 4096, 0),
    ("gzip", "multi.gz", 4096, 0),
    ("gzip", "weights.tar.gz", 4096, 0),
    ("tar", "ustar.tar", 600, 512),
    ("tar", "gnu.tar", 600, 512),
    ("tar", "pax.tar", 600, 512),
    ("tar", "weights.tar", 600, 512),
    ("pickle", "sample-p0.pkl", 2000, 0),
    ("pickle", "sample-p2.pkl", 2000, 0),
    ("pickle", "sample-p4.pkl", 2000, 0),
    ("zip", "stored.zip", 4096, 0),
    ("zip", "deflated.zip", 4096, 0),
    ("zip", "descriptor.zip", 4096, 0),
    ("zip", "zip64.zip", 4096, 0),
    ("zip", "sample.npz", 4096, 0),
    ("pytorch", "torch.pt", 2000, 0),
    ("pytorch", "torch-sd.pt", 2000, 0),
    ("pytorch", "torch-legacy.pt", 2000, 0),
    ("tflite", "tiny.tflite", 2000, 0),
    ("tflite", "metadata.tflite", 2000, 0),
]

PLUGINS = ["json", "safetensors", "deflate", "gzip", "tar", "flatbuffers", "zip", "pickle", "pytorch"]


_REG = {}


def registry():
    """The plugins of the release build, in one directory (copied: discovery wants ``<id>.so``)."""
    if "r" not in _REG:
        d = tempfile.mkdtemp(prefix="trunc-plugins-")
        for p in PLUGINS:
            shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_%s.so" % p), os.path.join(d, p + ".so"))
        for name in os.listdir(os.path.join(FIXTURES, "..", "bundles")):
            shutil.copy(os.path.join(FIXTURES, "..", "bundles", name), os.path.join(d, name))
        _REG["d"] = d
        _REG["r"] = Discovery().add_directory(d).scan()
    return _REG["r"]


class N:
    __slots__ = ("kind", "span", "value", "cut", "loaded", "children")


def tree(store, n):
    v = store.node(n)
    t = N()
    t.kind, t.span, t.value = v.kind, v.span, repr(v.value)
    t.cut = v.failed or v.truncated or bool(store.errors(n))
    t.loaded = v.loaded
    t.children = [tree(store, c) for c in store.children(n)]
    return t


def parse(parser, data):
    reg = registry()
    plugins, failed = reg.plugin_set()
    assert not failed, failed
    scanner = reg.scanner()
    store = Store()
    sources = SourceSet()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t")
        with open(path, "wb") as f:
            f.write(data)
        src = sources.add_file(store, path)
        driver = Driver(store, plugins, sources, ScanPolicy(), Config())
        m = scanner.match_for(parser)
        profile = reg.profile(m.name)
        data_file = profile.data_file if profile else None

        def bundle_file(_name):
            with open(data_file, "rb") as bf:
                return bf.read()

        root, state = scanner.open(driver, m, cbor.Span(src, 0, len(data)), bundle_file)
        return tree(store, root), state


def is_prefix(p, f, path):
    if p.loaded and f.loaded and p.kind != f.kind:
        return "%s: kind %s vs %s" % (path, p.kind, f.kind)
    if not p.loaded and f.loaded:
        if p.span != f.span and not p.cut:
            return "%s: unloaded node span" % path
        return None
    if not p.cut:
        grows = path == "root" and p.span and f.span and p.span.offset == f.span.offset and p.span.length <= f.span.length
        if p.span != f.span and not grows:
            return "%s: span %s vs %s" % (path, p.span, f.span)
        if p.value != f.value and not (path == "root" and len(p.children) < len(f.children)):
            return "%s: value differs" % path
    if len(p.children) > len(f.children):
        return "%s: %d children vs %d" % (path, len(p.children), len(f.children))
    for i, (a, b) in enumerate(zip(p.children, f.children)):
        e = is_prefix(a, b, "%s/%d" % (path, i))
        if e:
            return e
    return None


def max_end(n, source):
    ends = [n.span.offset + n.span.length] if n.span is not None and n.span.source == source else [0]
    return max(ends + [max_end(c, source) for c in n.children])


def any_cut(n):
    """A random access format cannot know it is whole from its root: it is whole when no node is cut."""
    return n.cut or any(any_cut(c) for c in n.children)


def spans_inside(n, source, limit, path):
    if n.kind != "tensor" and n.span is not None and n.span.source == source and n.span.offset + n.span.length > limit:
        return "%s: span reaches past %d" % (path, limit)
    for i, c in enumerate(n.children):
        e = spans_inside(c, source, limit, "%s/%d" % (path, i))
        if e:
            return e
    return None


def cuts(n, every, step):
    v = set(range(n + 1)) if n <= every else set(range(0, n + 1, max(n // 400, 1)))
    if step:
        for k in range(0, n + 1, step):
            v |= {max(k - 1, 0), k, min(k + 1, n)}
    v.add(n)
    return sorted(v)


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_tar.so")), "needs the release builds of the plugins")
class Truncation(unittest.TestCase):
    def check(self, parser, fixture, every, step):
        with open(os.path.join(FIXTURES, fixture), "rb") as f:
            data = f.read()
        whole, _ = parse(parser, data)
        used = whole.span.length if whole.span else len(data)
        if parser == "tar" and whole.children and whole.children[-1].span:
            # The end-of-archive blocks are optional: the archive is whole after its last entry's padding.
            sp = whole.children[-1].span
            used = -(-(sp.offset + sp.length) // 512) * 512
        if parser == "tflite":
            # Alignment padding may follow the last thing the tree names.
            used = max_end(whole, 1)
        if parser == "json":
            used = len(data[:used].rstrip())
        last = None
        for cut in cuts(len(data), every, step):
            ctx = "%s %s prefix %d/%d" % (parser, fixture, cut, len(data))
            p, state = parse(parser, data[:cut])
            e = is_prefix(p, whole, "root")
            self.assertIsNone(e, "%s: not a prefix of the whole tree: %s" % (ctx, e))
            e = spans_inside(p, 1, cut, "root")
            self.assertIsNone(e, "%s: %s" % (ctx, e))
            if cut < used:
                clean = (not p.cut) and p.span is not None and p.span.length <= cut and len(p.children) < len(whole.children)
                random_access_cut = parser == "tflite" and any_cut(p)
                self.assertTrue(p.cut or state != DONE or clean or random_access_cut, "%s: the root looks complete" % ctx)
            else:
                self.assertEqual(p.value, whole.value, ctx)
                self.assertEqual(len(p.children), len(whole.children), ctx)
            if last is not None:
                e = is_prefix(last[1], p, "root")
                self.assertIsNone(e, "%s: the tree of prefix %d is not a prefix of this one: %s" % (ctx, last[0], e))
            last = (cut, p)

    def test_empty_prefix_is_never_a_complete_file(self):
        for parser, fixture, _, _ in CASES:
            p, state = parse(parser, b"")
            self.assertTrue(p.cut or state != DONE, "%s: an empty file cannot be a complete %s" % (parser, fixture))


def _add(case):
    def test(self):
        self.check(*case)

    setattr(Truncation, "test_%s_%s" % (case[0], case[1].replace(".", "_").replace("-", "_")), test)


for _c in CASES:
    _add(_c)

if __name__ == "__main__":
    unittest.main()
