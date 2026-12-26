"""The gguf plugin: the fixture's whole tree, damaged files, and two oracles that did not come from this project's
code: samples written by gguf-py with the values its reader gives (``oracle.json``), and the current pparse parser
(read only, in its own process)."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES, registry
from thirdparty.pparse import cbor
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

sys.path.insert(0, os.path.join(FIXTURES, "generators"))
from gguf import ARRAY, BOOL, F32, METADATA, STRING, TENSORS, U8, U32, gguf  # noqa: E402

OLD = os.path.abspath(os.path.join(FIXTURES, "..", "..", "thirdparty_pparse"))
SAMPLES = os.path.join(OLD, "tests", "labs", "gguf", "samples")
OLD_SCRIPT = """
import json, sys
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.gguf import Gguf
def plain(v):
    if isinstance(v, pparse.Node):
        v = v.value
        return [plain(i) for i in v["items"]] if v["items"] is not None else v["count"]
    return v
out = {}
for path in sys.argv[1:]:
    g = Gguf().open_fpath(path)
    v = g._value()
    out[path] = {
        "version": g.version(), "endian": g.endian(), "alignment": v["alignment"], "data_offset": v["data_start"],
        "metadata": {k: plain(x) for k, x in g.metadata().items()},
        "tensors": [[t["name"], t["type"], t["dims"], t["shape"], t["abs_offset"], t["nbytes"], bool(t["errors"])] for t in v["tensors"]],
    }
print(json.dumps(out))
"""


def parse(path, parser, config=Config(), load=True):
    """(store, root, sources) of a file."""
    plugins, failed = registry().plugin_set()
    assert not failed, failed
    store, sources = Store(), SourceSet()
    sid = sources.add_file(store, path)
    driver = Driver(store, plugins, sources, ScanPolicy(), config)
    root = driver.add_root(parser, None, None, cbor.Span(sid, 0, sources.length(sid)))
    (driver.load_all if load else driver.load)(root)
    return store, root, sources


def fields(store, n):
    return dict(store.node(n).value.pairs)


def errors(store, n):
    return [(e.code, e.message) for _, e in store.errors(n)]


def items(store, n):
    """An array node as a list; numbers that stay in the file as their count."""
    out = []
    for c in store.children(n):
        kind, v = store.node(c).kind, store.node(c).value
        out.append(items(store, c) if kind == "array" else v if kind == "string" else dict(v.pairs).get("value", dict(v.pairs)["count"]))
    return out


def text(v):
    """A value as the old parser would give it."""
    if isinstance(v, list):
        return [text(i) for i in v]
    if isinstance(v, cbor.Float):
        return struct.unpack("<f" if v.width == 32 else "<d", v.bits.to_bytes(v.width // 8, "little"))[0]
    return v.raw.decode("utf-8", "replace") if isinstance(v, cbor.EncodedText) else v


def summary(path):
    store, root, sources = parse(path, "gguf")
    sources.close()
    v = fields(store, root)
    meta, *tensors = store.children(root)
    out = {"version": v["version"], "endian": "<" if v["byte_order"] == "little" else ">", "alignment": v["alignment"], "data_offset": v["data_offset"], "metadata": {}, "tensors": []}
    assert v["metadata_count"] == store.child_count(meta)
    for n in store.children(meta):
        m, kids = fields(store, n), list(store.children(n))
        out["metadata"][m["name"]] = text(items(store, kids[0]) if kids else m.get("value", [] if m.get("count") == 0 else m.get("count")))
    for n in tensors:
        t, span = fields(store, n), store.node(n).span
        out["tensors"].append([t["name"], t.get("dtype"), t["dims"], t["shape"], span.offset, t["nbytes"], "error" in t])
        assert span.length == t["nbytes"]
    return out


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_gguf.so")), "needs the release plugins")
class Gguf(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def open(self, data, **kw):
        path = os.path.join(self.tmp.name, "t.gguf")
        with open(path, "wb") as f:
            f.write(data)
        store, root, sources = parse(path, "gguf", **kw)
        self.addCleanup(sources.close)
        return store, root

    def test_the_fixture(self):
        s = summary(os.path.join(FIXTURES, "plain.gguf"))
        self.assertEqual((s["version"], s["endian"], s["alignment"]), (3, "<", 64))
        want = {k: v for k, t, v in METADATA if t != ARRAY}
        want.update({"t.bool": True, "tokenizer.ggml.tokens": ["<s>", "", "café", "\ufffd"], "tokenizer.ggml.scores": [0.0, -1.5],
                     "t.many": 257, "t.nested": [[1, 2], [["x"]], []], "t.none": []})
        self.assertEqual(s["metadata"], want)
        self.assertEqual([t[:4] for t in s["tensors"]], [["token_embd.weight", "Q4_0", [32, 2], [2, 32]], ["blk.0.attn_q.weight", "F32", [3, 2], [2, 3]], ["output", "F16", [5], [5]]])
        with open(os.path.join(FIXTURES, "plain.gguf"), "rb") as f:
            data = f.read()
        for i, (*_, offset, nbytes, bad) in enumerate(s["tensors"]):
            self.assertEqual((data[offset : offset + nbytes], bad), (bytes([i + 1]) * nbytes, False))

    def test_gguf_py_read_the_samples_the_same(self):
        if not os.path.isdir(SAMPLES):
            self.skipTest("the samples are not here")
        with open(os.path.join(SAMPLES, "oracle.json")) as f:
            oracle = json.load(f)
        self.assertGreater(len(oracle), 4)
        for name, want in oracle.items():
            with self.subTest(name):
                got = summary(os.path.join(SAMPLES, name))
                self.assertEqual((got["alignment"], got["endian"]), (want["alignment"], want["endian"]))
                self.assertEqual([[t[0], t[1], t[2], t[4], t[5]] for t in got["tensors"]],
                                 [[t["name"], t["type"], t["shape"], t["data_offset"], t["n_bytes"]] for t in want["tensors"]])

    def test_the_old_parser_reads_the_same(self):
        paths = [os.path.join(FIXTURES, n) for n in ("plain.gguf", "big-endian.gguf", "v1.gguf")]
        if os.path.isdir(SAMPLES):
            paths += sorted(os.path.join(SAMPLES, n) for n in os.listdir(SAMPLES) if n.endswith(".gguf"))
        env = dict(os.environ, PYTHONPATH=os.path.join(OLD, "src"))
        r = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT] + paths, capture_output=True, env=env, timeout=120, cwd=self.tmp.name)
        if r.returncode:
            self.skipTest("the old parser is not available: " + r.stderr.decode()[-200:])
        for path, want in json.loads(r.stdout).items():
            with self.subTest(os.path.basename(path)):
                got = summary(path)
                if want["metadata"].get("t.many"):
                    want["metadata"]["t.many"] = len(want["metadata"]["t.many"])
                if not got["tensors"]:
                    want["data_offset"] = got["data_offset"]  # the old parser does not say where no data begins
                self.assertEqual(got, want)

    def test_a_vocabulary_is_loaded_only_when_asked_for(self):
        store, root = self.open(gguf([("tokens", ARRAY, (STRING, ["t%d" % i for i in range(30000)])), ("last", U32, 7)], TENSORS), load=False)
        meta, *tensors = store.children(root)
        tokens, last = store.children(meta)
        (array,) = store.children(tokens)
        self.assertEqual((store.node(array).loaded, store.child_count(array), len(tensors)), (False, 0, 3))
        self.assertEqual(fields(store, last)["value"], 7)

    def test_long_text_stays_in_the_file(self):
        for n in (65536, 65537, 300000):
            store, root = self.open(gguf([("a", STRING, "x" * n), ("b", ARRAY, (STRING, ["y" * n, "z"])), ("c", U8, 1)], []))
            a, b, c = store.children(next(iter(store.children(root))))
            self.assertEqual(fields(store, a).get("length", len(fields(store, a).get("value", ""))), n)
            self.assertEqual("value" in fields(store, a), n == 65536)
            self.assertEqual(store.node(a).span.length, n)
            y, z = store.children(next(iter(store.children(b))))
            self.assertEqual((store.node(y).span.length, store.node(z).value, fields(store, c)["value"]), (n, "z", 1))

    def test_tensors_that_are_wrong_in_themselves(self):
        cases = {
            "the size of this ggml type is not known": [("a", [4], 4)],
            "the first dimension is not a multiple of the block size": [("a", [31, 2], 2)],
            "the tensor has no dimensions": [("a", [], 0)],
            "the offset is not a multiple of the alignment": [("a", [4], 0, 4)],
            "the data does not begin where that of the tensor before it ends": [("a", [4], 0), ("b", [4], 0, 64)],
            "the name is longer than 63 bytes": [("n" * 64, [4], 0)],
            "the name is there more than once": [("a", [4], 0), ("a", [4], 0)],
            "the tensor's offset is too large": [("a", [4], 0, 2**64 - 32)],
        }
        for message, tensors in cases.items():
            with self.subTest(message):
                store, root = self.open(gguf([], tensors))
                _, *nodes = store.children(root)
                self.assertEqual(len(nodes), len(tensors))
                self.assertEqual(fields(store, nodes[-1]).get("error"), message)

    def test_a_tensor_that_cannot_be(self):
        data = gguf([], [("a", [3, 5], 0)])
        for dims, error, nbytes in (([2**40, 2**40], "the tensor is too large", None), ([2**63, 0], None, 0)):
            raw = data.replace(b"".join(d.to_bytes(8, "little") for d in (3, 5)), b"".join(d.to_bytes(8, "little") for d in dims))
            store, root = self.open(raw)
            v = fields(store, list(store.children(root))[1])
            self.assertEqual((v["dims"], v.get("error"), v["nbytes"]), (dims, error, nbytes))

    def test_files_that_are_wrong_as_a_whole(self):
        ok = gguf([], TENSORS)
        big = lambda n: n.to_bytes(8, "little")  # noqa: E731
        head = b"GGUF\x03\0\0\0"
        nested = big(1) + b"k" + (9).to_bytes(4, "little") + ((9).to_bytes(4, "little") + big(1)) * 40
        cases = [
            (b"GGML" + ok[4:], "unsupported", "not a GGUF file"),
            (b"GGUF\x04" + ok[5:], "unsupported", "the version is not 1, 2 or 3"),
            (head + big(2**33) + big(0), "malformed", "more than 2^32 tensors or metadata keys"),
            (head + big(0) + big(1) + big(70000), "malformed", "a metadata key is longer than 65535 bytes"),
            (head + big(0) + big(1) + big(1) + b"k" + (13).to_bytes(4, "little"), "unsupported", "a metadata value has an unknown type"),
            (head + big(0) + big(1) + nested, "limit", "arrays nest more than 32 deep"),
            (head + big(0) + big(2**32), "truncated", "the file ends inside the metadata"),
            (head + big(1) + big(0) + big(1) + b"t" + (5).to_bytes(4, "little"), "malformed", "a tensor has more than 4 dimensions"),
            (ok[:-40], "truncated", "tensor data extends past the end of the file"),
            (ok + bytes(33), "malformed", "bytes after the last tensor"),
            (gguf([("general.alignment", U32, 48)], []), "malformed", "general.alignment is not a u32 that is a power of two"),
            (gguf([("general.alignment", F32, 32.0)], []), "malformed", "general.alignment is not a u32 that is a power of two"),
        ]
        for data, code, message in cases:
            with self.subTest(message):
                store, root = self.open(data)
                self.assertEqual(errors(store, root), [(code, message)])

    def test_a_key_that_is_there_twice(self):
        store, root = self.open(gguf([("a", BOOL, 1), ("a", BOOL, 0)], []))
        first, second = store.children(next(iter(store.children(root))))
        self.assertEqual((errors(store, first), errors(store, second)), ([], [("malformed", "the key is there more than once")]))


if __name__ == "__main__":
    unittest.main()
