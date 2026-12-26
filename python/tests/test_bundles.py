"""The committed schema bundles (bundles/) decode, match their digests, record the compiler's version, and
regenerate byte for byte with tools/bundles/make_bundles.py (when flatc and protoc are installed)."""

import hashlib
import os
import shutil
import subprocess
import sys
import unittest

from thirdparty.pparse import msg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUNDLES = os.path.join(ROOT, "bundles")


class Bundles(unittest.TestCase):
    def test_tflite_bundle(self):
        with open(os.path.join(BUNDLES, "tflite.pparse-bundle"), "rb") as f:
            b = msg.decode_bundle(f.read())
        self.assertEqual((b.id, b.plugin), ("tflite", "flatbuffers"))
        self.assertRegex(b.version, r"^\d+\.flatc-\d+\.\d+\.\d+$")
        self.assertEqual([p.name for p in b.profiles], ["tflite", "tflite-metadata"])
        for fl in b.files:
            with open(os.path.join(BUNDLES, fl.path), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).digest(), fl.digest, fl.path)
        self.assertEqual([m for m in b.profiles[0].identification.magic], [(4, b"TFL3")])

    def test_onnx_bundle(self):
        with open(os.path.join(BUNDLES, "onnx.pparse-bundle"), "rb") as f:
            b = msg.decode_bundle(f.read())
        self.assertEqual((b.id, b.plugin, [p.name for p in b.profiles], b.files[0].format), ("onnx", "protobuf", ["onnx"], "FileDescriptorSet"))
        self.assertRegex(b.version, r"^\d+\.protoc-\d+\.\d+(\.\d+)?$")
        with open(os.path.join(BUNDLES, b.files[0].path), "rb") as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).digest(), b.files[0].digest)
        self.assertTrue(data.endswith(b".onnx.ModelProto"))

    @unittest.skipUnless(shutil.which("flatc") and shutil.which("protoc"), "needs flatc and protoc")
    def test_regenerates_reproducibly(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "bundles", "make_bundles.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
