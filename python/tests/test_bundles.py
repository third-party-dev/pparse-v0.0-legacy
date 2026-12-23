"""The committed schema bundles (bundles/) decode, match their digests, record the flatc version, and
regenerate byte for byte with tools/bundles/make_bundles.py (when flatc is installed)."""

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

    @unittest.skipUnless(shutil.which("flatc"), "needs flatc")
    def test_regenerates_reproducibly(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "bundles", "make_bundles.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
