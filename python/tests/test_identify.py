"""Entries of zip, tar and gzip are identified by the host with the rules for files (spec/identification.md,
"Inside containers"): every file of the identification test, packed into one archive, opens with the parser it
opens with on its own, on both hosts. And what a missing plugin leaves behind."""

import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
import gzip

from tests.test_loaders import TARGET
from tests.test_probe import FIXTURE_PARSERS, made
from tests.test_truncation import FIXTURES, registry
from tests.test_two_host import rust_binary
from thirdparty.pparse import cbor
from thirdparty.pparse.discovery import Discovery
from thirdparty.pparse.driver import Config, Driver
from thirdparty.pparse.scanner import ScanPolicy
from thirdparty.pparse.sources import SourceSet
from thirdparty.pparse.store import Store


def open_file(plugins, path, config=Config()):
    reg = Discovery().add_directory(plugins).scan()
    loaded, failed = reg.plugin_set()
    assert not failed, failed
    store, sources = Store(), SourceSet()
    sid = sources.add_file(store, path)
    span = cbor.Span(sid, 0, sources.length(sid))
    driver = Driver(store, loaded, sources, ScanPolicy(), config)
    ((plugin, profile),) = driver.identify(path, span)
    assert profile is None
    root = driver.add_root(plugin, None, None, span)
    driver.load_all(root)
    sources.close()
    return store, root


def opened(store, n, out=None):
    """Every entry's name (or a gzip stream's) with the parsers its data was opened with."""
    out = {} if out is None else out
    v = store.node(n)
    if v.kind == "entry" or v.kind == "stream":
        name = next((x for k, x in v.value.pairs if k == "name"), "")
        found = []
        todo = list(store.children(n))
        for c in todo:
            w = store.node(c)
            if w.kind == "data" and w.parser.id == v.parser.id:
                todo.extend(store.children(c))
            else:
                found.append((w.parser.id, c))
        out[name] = found
        return out
    for c in store.children(n):
        opened(store, c, out)
    return out


@unittest.skipUnless(os.path.exists(os.path.join(TARGET, "release", "libpparse_plugin_zip.so")), "needs the release plugins")
class InContainers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pparse-identify-")
        registry()
        from tests.test_truncation import _REG

        cls.plugins = os.path.join(cls.tmp, "plugins")
        shutil.copytree(_REG["d"], cls.plugins)
        shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_safetensors_index.so"), os.path.join(cls.plugins, "safetensors_index.so"))
        files = os.path.join(cls.tmp, "files")
        os.mkdir(files)
        want = {os.path.join(files, n): p for n, p in made(files).items() if not n.startswith("many")}
        want.update({os.path.join(FIXTURES, n): p for n, p in FIXTURE_PARSERS.items()})
        # Bytes that only start like a pickle.
        noise = os.path.join(files, "noise.bin")
        with open(noise, "wb") as f:
            f.write(b"\x80\x02" + bytes(range(128, 256)) * 9)
        want[noise] = None
        # An empty entry is not opened: there is nothing to see.
        cls.want = {"some/dir/" + os.path.basename(p): (None if os.path.getsize(p) == 0 else w) for p, w in want.items()}
        cls.archives = {k: os.path.join(cls.tmp, k) for k in ("all.tar", "all.zip", "all.tar.gz")}
        with tarfile.open(cls.archives["all.tar"], "w") as t, zipfile.ZipFile(cls.archives["all.zip"], "w") as z:
            for i, p in enumerate(want):
                name = "some/dir/" + os.path.basename(p)
                t.add(p, name)
                z.write(p, name, zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)
        with open(cls.archives["all.tar"], "rb") as f, open(cls.archives["all.tar.gz"], "wb") as g:
            g.write(gzip.compress(f.read()))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check(self, store, root):
        got = opened(store, root)
        for name, parser in self.want.items():
            with self.subTest(name):
                plugin = {"tflite": "flatbuffers"}.get(parser, parser)
                self.assertEqual([p for p, _ in got[name]], [plugin] if plugin else [])

    def test_a_tar(self):
        self.check(*open_file(self.plugins, self.archives["all.tar"]))

    def test_a_zip(self):
        self.check(*open_file(self.plugins, self.archives["all.zip"]))

    def test_a_tar_in_a_gzip(self):
        store, root = open_file(self.plugins, self.archives["all.tar.gz"])
        ((parser, tar),) = opened(store, root)[""]
        self.assertEqual(parser, "tar")
        self.check(store, tar)

    def test_the_rust_host_makes_the_same_store(self):
        rust = rust_binary()
        if rust is None:
            self.skipTest("the Rust host cannot be built here")
        for name, path in self.archives.items():
            with self.subTest(name):
                r = subprocess.run([rust, "parse", path, "--plugins", self.plugins, "--dump", "bin"], capture_output=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                store, _ = open_file(self.plugins, path)
                self.assertTrue(store.dump() == r.stdout, "the dumps differ")

    def test_probes_are_not_recorded(self):
        rust = rust_binary()
        if rust is None:
            self.skipTest("the Rust host cannot be built here")
        rec = os.path.join(self.tmp, "rec")
        subprocess.run([rust, "parse", self.archives["all.tar"], "--plugins", self.plugins, "--record", rec], check=True, capture_output=True)
        for f in ("pytorch", "tar", "json", "pickle"):
            r = subprocess.run([rust, "replay", os.path.join(rec, f + ".steps"), "--plugins", self.plugins], capture_output=True)
            self.assertEqual(r.returncode, 0, (f, r.stdout, r.stderr))
            with open(os.path.join(rec, f + ".steps"), "rb") as g:
                self.assertNotIn(cbor.encode("probe"), g.read(), f)

    def test_a_missing_plugin_fails_only_its_own_node(self):
        few = os.path.join(self.tmp, "few")
        os.mkdir(few)
        for p in ("tar", "zip", "pytorch", "deflate"):
            shutil.copy(os.path.join(TARGET, "release", "libpparse_plugin_%s.so" % p), os.path.join(few, p + ".so"))
        path = os.path.join(self.tmp, "one.tar")
        with tarfile.open(path, "w") as t:
            t.add(os.path.join(FIXTURES, "torch.pt"), "a/torch.pt")
            t.add(os.path.join(FIXTURES, "torch.pt"), "b/other.pt")
        store, root = open_file(few, path)
        self.assertFalse(store.node(root).failed)
        got = opened(store, root)
        self.assertEqual([[p for p, _ in v] for v in got.values()], [["pytorch"], ["pytorch"]])
        for ((_, pt),) in got.values():
            messages = []

            def walk(n):
                messages.extend(e[1] if isinstance(e, tuple) else e.message for e in store.errors(n))
                for c in store.children(n):
                    walk(c)

            walk(pt)
            self.assertIn("no plugin for the parser pickle", str(messages))
        rust = rust_binary()
        if rust is not None:
            r = subprocess.run([rust, "parse", path, "--plugins", few, "--dump", "bin"], capture_output=True)
            self.assertTrue(store.dump() == r.stdout, r.stderr)


if __name__ == "__main__":
    unittest.main()
