"""The safetensors index plugin (Python RPC, ``thirdparty.pparse.examples.safetensors_index``): the sharded
fixture, an index of 300 tensors over 3 shards (several pages of keys), no ``metadata``, a shard that is not a
file name, a missing ``weight_map``, an index that is cut. The plugin is selected by name here;
identification by content is in test_probe.py.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES
from thirdparty.pparse import cbor
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store

PYDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODULE = "thirdparty.pparse.examples.safetensors_index"


def plugin_dir(record=None):
    d = tempfile.mkdtemp(prefix="stindex-")
    with open(os.path.join(d, "safetensors_index.pparse-rpc"), "w") as f:
        f.write("exec %s\narg -m\narg %s\nenv PYTHONPATH=%s\n" % (sys.executable, MODULE, PYDIR))
        if record:
            f.write("env PPARSE_RECORD=%s\n" % record)
    shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_json.so"), os.path.join(d, "json.so"))
    return d


def parse(data, record=None):
    d = plugin_dir(record)
    try:
        reg = Discovery().add_directory(d).scan()
        plugins, failed = reg.plugin_set()
        assert not failed, failed
        scanner = reg.scanner()
        store, sources = Store(), SourceSet()
        path = os.path.join(d, "x.safetensors.index.json")
        with open(path, "wb") as f:
            f.write(data)
        sid = sources.add_file(store, path)
        driver = Driver(store, plugins, sources, ScanPolicy(), Config())
        root, state = scanner.open(driver, scanner.match_for("safetensors_index"), cbor.Span(sid, 0, len(data)), lambda _: None)
        return store, root, state
    finally:
        shutil.rmtree(d, ignore_errors=True)


def pairs(v):
    return dict(v.pairs) if v is not None and hasattr(v, "pairs") else None


def refs(store, root):
    return [pairs(store.node(c).value) for c in store.children(root) if store.node(c).kind == "ref"]


def shards(store, root):
    return [pairs(store.node(c).value) for c in store.children(root) if store.node(c).kind == "shard"]


class IndexTests(unittest.TestCase):
    def test_the_sharded_fixture(self):
        with open(os.path.join(FIXTURES, "model.safetensors.index.json"), "rb") as f:
            data = f.read()
        store, root, state = parse(data)
        self.assertEqual(state, "done")
        want = json.loads(data)
        self.assertEqual([(r["name"], r["shard"]) for r in refs(store, root)], list(want["weight_map"].items()))
        self.assertEqual([(s["name"], s["tensors"]) for s in shards(store, root)], [("model-00001-of-00002.safetensors", 1), ("model-00002-of-00002.safetensors", 1)])
        v = pairs(store.node(root).value)
        self.assertEqual((v["tensor_count"], v["shard_count"]), (2, 2))
        self.assertEqual(pairs(v["metadata"]), {"total_size": 2})

    def test_many_tensors_page_through(self):
        wm = {"layer.%03d.weight" % i: "model-%05d-of-00003.safetensors" % (1 + i % 3) for i in range(300)}
        data = json.dumps({"metadata": {"total_size": 123, "format": "pt"}, "weight_map": wm}, indent=2).encode()
        store, root, state = parse(data)
        self.assertEqual(state, "done")
        self.assertEqual([(r["name"], r["shard"]) for r in refs(store, root)], list(wm.items()))
        self.assertEqual([(s["name"], s["tensors"]) for s in shards(store, root)], [("model-%05d-of-00003.safetensors" % k, 100) for k in (1, 2, 3)])
        self.assertEqual(pairs(store.node(root).value)["tensor_count"], 300)

    def test_metadata_is_optional_and_an_empty_map_is_fine(self):
        for body, count in [(b'{"weight_map": {"a": "s.safetensors"}}', 1), (b'{"weight_map": {}}', 0)]:
            store, root, state = parse(body)
            self.assertEqual(state, "done", body)
            v = pairs(store.node(root).value)
            self.assertEqual(v["tensor_count"], count)
            self.assertNotIn("metadata", v)

    def test_a_shard_that_is_not_a_name(self):
        store, root, state = parse(b'{"weight_map": {"a": 3, "b": "s.safetensors"}}')
        self.assertEqual(state, "done")
        children = [c for c in store.children(root) if store.node(c).kind == "ref"]
        self.assertEqual([len(store.errors(c)) for c in children], [1, 0])
        self.assertEqual([s["name"] for s in shards(store, root)], ["s.safetensors"])

    def test_bad_indexes(self):
        for body in [b'{"metadata": {}}', b'{"weight_map": []}', b"[]", b"", b'{"weight_map": {"a": "x"']:
            store, root, state = parse(body)
            self.assertEqual(state, "failed", body)
            self.assertTrue(store.errors(root), body)


if __name__ == "__main__":
    unittest.main()
