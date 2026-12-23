"""The Rust port of the safetensors index plugin against the Python RPC plugin it was ported from (6ki7):
the host records every step of the Python plugin (``--record``), and ``pparse replay`` feeds the recorded
inputs to the native and to the WASM build; every output must be byte-identical. Both hosts replay.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES
from tests.test_two_host import PYDIR, rust_binary

MODULE = "thirdparty.pparse.examples.safetensors_index"


def write(d, name, data):
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(data)
    return path


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rust = rust_binary()
        cls.tmp = tempfile.mkdtemp(prefix="index-replay-")
        so = lambda n: os.path.join(TARGET, "release", "libpparse_plugin_%s.so" % n)
        wasm = lambda n: os.path.join(TARGET, "wasm32v1-none", "release", "pparse_plugin_%s.wasm" % n)
        cls.rpc = os.path.join(cls.tmp, "rpc")
        cls.native = os.path.join(cls.tmp, "native")
        cls.wasm = os.path.join(cls.tmp, "wasm")
        for d in (cls.rpc, cls.native, cls.wasm):
            os.makedirs(d)
        write(cls.rpc, "safetensors_index.pparse-rpc", "exec %s\narg -m\narg %s\nenv PYTHONPATH=%s\n" % (sys.executable, MODULE, os.path.abspath(PYDIR)))
        shutil.copy(so("json"), os.path.join(cls.rpc, "json.so"))
        shutil.copy(so("json"), os.path.join(cls.native, "json.so"))
        shutil.copy(so("safetensors_index"), os.path.join(cls.native, "safetensors_index.so"))
        shutil.copy(wasm("json"), os.path.join(cls.wasm, "json.wasm"))
        shutil.copy(wasm("safetensors_index"), os.path.join(cls.wasm, "safetensors_index.wasm"))
        wm = {"layer.%03d.weight" % i: "model-%05d-of-00003.safetensors" % (1 + i % 3) for i in range(300)}
        cls.files = {
            "sharded": os.path.join(FIXTURES, "model.safetensors.index.json"),
            "big": write(cls.tmp, "big.safetensors.index.json", json.dumps({"metadata": {"total_size": 1, "format": "pt"}, "weight_map": wm}, indent=1)),
            "mixed": write(cls.tmp, "mixed.safetensors.index.json", '{"weight_map": {"a": 3, "b": "s.safetensors", "c": "s.safetensors"}}'),
            "no_map": write(cls.tmp, "nomap.safetensors.index.json", '{"metadata": {}}'),
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_host(self, *args):
        env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
        return subprocess.run([self.rust, *args], capture_output=True, env=env)

    def test_replay_is_identical(self):
        if self.rust is None:
            self.skipTest("the Rust host cannot be built here")
        for name, path in self.files.items():
            rec = os.path.join(self.tmp, "rec-" + name)
            os.makedirs(rec, exist_ok=True)
            r = self.run_host("parse", path, "--plugins", self.rpc, "--parser", "safetensors_index", "--record", rec, "--dump", "bin")
            self.assertIn(r.returncode, (0, 1), r.stderr.decode())  # 1: the root failed (an index without weight_map)
            self.assertGreater(len(r.stdout), 0, name)
            steps = os.path.join(rec, "safetensors_index.steps")
            self.assertTrue(os.path.exists(steps), name)
            for kind, d in (("native", self.native), ("wasm", self.wasm)):
                with self.subTest(file=name, kind=kind):
                    r2 = self.run_host("replay", steps, "--plugin", "safetensors_index", "--plugins", d)
                    self.assertEqual(r2.returncode, 0, (r2.stdout + r2.stderr).decode())
                    self.assertNotIn(b"differs", r2.stdout)
                    # and the port gives the same store as the Python plugin
                    r3 = self.run_host("parse", path, "--plugins", d, "--parser", "safetensors_index", "--dump", "bin")
                    self.assertEqual(r3.stdout, r.stdout)

    def test_python_host_replays_too(self):
        if self.rust is None:
            self.skipTest("the Rust host cannot be built here")
        rec = os.path.join(self.tmp, "rec-sharded")
        if not os.path.exists(rec):
            self.test_replay_is_identical()
        env = dict(os.environ, PYTHONPATH=os.path.abspath(PYDIR))
        r = subprocess.run([sys.executable, "-m", "thirdparty.pparse", "replay", os.path.join(rec, "safetensors_index.steps"), "--plugin", "safetensors_index", "--plugins", self.native], capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr).decode())
        self.assertNotIn(b"differs", r.stdout)


if __name__ == "__main__":
    unittest.main()
