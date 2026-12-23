"""explore_graph.py: what is parsed from an entry is reached through the entry."""

import json
import os
import subprocess
import tarfile
import tempfile
import unittest
import zipfile

import explore_graph
from tests.test_loaders import TARGET
from tests.test_truncation import FIXTURES
from tests.test_two_host import rust_binary

PLUGINS = os.path.join(TARGET, "release")


@unittest.skipUnless(os.path.exists(os.path.join(PLUGINS, "libpparse_plugin_pytorch.so")), "needs the release plugins")
class ExploreGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pparse = rust_binary()
        if cls.pparse is None:
            raise unittest.SkipTest("the Rust host cannot be built here")

    def load(self, path):
        out = subprocess.run([self.pparse, "parse", path, "--plugins", PLUGINS, "--dump", "json"], capture_output=True, check=True)
        return explore_graph.Graph(json.loads(out.stdout))

    def test_a_checkpoint(self):
        g = self.load(os.path.join(FIXTURES, "torch.pt"))
        archive, tensor = g.root
        self.assertEqual(tensor.value["name"], "weight")
        self.assertIn("torch/data/0", archive.names())
        pickle = archive["torch/data.pkl"]
        self.assertEqual((pickle.keys(), pickle["weight"].value), (["weight"], "call"))
        self.assertEqual(pickle["weight"][1][1].value, 0)
        self.assertEqual([c.kind for c in archive["torch/data/0"]], ["data"], "raw data only")
        whole = g.root.to_python()
        self.assertEqual(list(whole[0][0]["content"]), ["weight"])
        self.assertNotIn("content", whole[0][1])
        with self.assertRaises(KeyError):
            archive["nope"]

    def test_json_in_a_zip_in_a_tar(self):
        with tempfile.TemporaryDirectory() as d:
            z, t = os.path.join(d, "in.zip"), os.path.join(d, "a.tar")
            with zipfile.ZipFile(z, "w") as f:
                f.writestr("only.json", '{"x": {"y": [1, 2]}}')
            with tarfile.open(t, "w") as f:
                f.add(z, "in.zip")
            g = self.load(t)
            self.assertEqual(g.root["in.zip"]["only.json"]["x"]["y"][1].value, 2)
            self.assertEqual(g.root.names(), ["in.zip"])
            self.assertEqual(g.root.to_python()[0]["content"][0]["content"], {"x": {"y": [1, 2]}})


if __name__ == "__main__":
    unittest.main()
