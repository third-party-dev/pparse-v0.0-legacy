"""pparse-web (yannt-bf5g): the host core compiled to WASM, run by the JavaScript embedder web/pparse.mjs in node, gives the same
binary dump as the native host with the same WASM plugins; the demo's CBOR decoder reads the dump. Skipped without node or the
WASM builds (web/build.sh)."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest

from tests.test_loaders import PYDIR, TARGET
from tests.test_truncation import FIXTURES

WEB = os.path.join(PYDIR, "..", "web")
WASM = os.path.join(TARGET, "wasm32v1-none", "release")
HOST = os.path.join(WASM, "pparse_web.wasm")
RUST = os.path.join(TARGET, "release", "pparse")
NODE = shutil.which("node")
PLUGINS = ("json", "safetensors")


@unittest.skipUnless(NODE and os.path.exists(HOST) and os.path.exists(RUST) and all(os.path.exists(os.path.join(WASM, "pparse_plugin_%s.wasm" % p)) for p in PLUGINS), "needs node and the WASM builds")
class Web(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        for p in PLUGINS:
            shutil.copy(os.path.join(WASM, "pparse_plugin_%s.wasm" % p), os.path.join(cls.dir, p + ".wasm"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def web(self, path):
        unipath = "file://" + os.path.abspath(path)
        return subprocess.run([NODE, os.path.join(WEB, "node-parse.mjs"), HOST, self.dir, path, unipath], capture_output=True, timeout=300)

    def test_same_dump_as_the_native_host(self):
        cases = ["model.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "mixed.json", "model.safetensors.index.json"]
        for name in cases:
            with self.subTest(name=name):
                path = os.path.join(FIXTURES, name)
                web = self.web(path)
                native = subprocess.run([RUST, "parse", path, "--dump", "bin", "--plugins", self.dir], capture_output=True, timeout=300)
                self.assertEqual(web.returncode, native.returncode, web.stderr)
                self.assertEqual(web.stdout, native.stdout)

    def test_not_identified(self):
        path = os.path.join(FIXTURES, "matrix.npy")
        self.assertEqual(self.web(path).returncode, 11)

    def test_decode_dump(self):
        script = (
            "import {decodeDump} from %s; import {readFileSync} from 'node:fs';"
            "const r = decodeDump(new Uint8Array(readFileSync(%s)));"
            "console.log(JSON.stringify(r.map(x => x[0])));"
        )
        path = os.path.join(FIXTURES, "model.safetensors")
        dump = os.path.join(self.dir, "dump.bin")
        with open(dump, "wb") as f:
            f.write(self.web(path).stdout)
        r = subprocess.run([NODE, "--input-type=module", "-e", script % (json.dumps("file://" + os.path.abspath(os.path.join(WEB, "pparse.mjs"))), json.dumps(dump))], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        kinds = json.loads(r.stdout)
        self.assertEqual((kinds[0], kinds[-1]), ("header", "end"))
        self.assertIn("node", kinds)


if __name__ == "__main__":
    unittest.main()
