"""The tensors of a Circle model by name, against the view of the current pparse (read only, in its own process)."""

import hashlib
import json
import os
import subprocess
import sys
import unittest

from tests.test_formats import opened
from tests.test_tflite import OLD
from tests.test_truncation import FIXTURES

OLD_SCRIPT = """
import hashlib, json, sys
from thirdparty.pparse.view.circle import Circle
v = Circle().open_fpath(sys.argv[1])
out = []
for i, sg in enumerate(v.subgraphs()):
    for t in sg.tensors:
        data = hashlib.sha256(bytes(t.get_data_bytes())).hexdigest() if t.data_ref()["length"] else None
        out.append([t.name, i, t.index, t.type_id, [int(d) for d in t.get_shape()], t.nbytes, t.compression, data])
print(json.dumps(out))
"""


class Tensors(unittest.TestCase):
    def test_against_the_old_view(self):
        if not os.path.isdir(OLD):
            self.skipTest("the current pparse is not here")
        for name in ("classic.circle", "modern.circle"):
            with self.subTest(name):
                path = os.path.join(FIXTURES, name)
                run = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, path], capture_output=True, env=dict(os.environ, PYTHONPATH=OLD), timeout=100, check=True, cwd=FIXTURES)
                r, root = opened(path, "ns+circle:/")
                got = []
                for n in r.store.children(r.store.children(root)[1]):
                    node = r.store.node(n)
                    v = dict(node.value.pairs)
                    data = b"".join(r.pieces(node.span)) if node.span else None
                    got.append([v["name"], v["subgraph"], v["index"], v["circle_type"], v["shape"], v["nbytes"], v.get("compression", "NONE"), data and hashlib.sha256(data).hexdigest()])
                    self.assertEqual("error" in v, v["name"] == "mx")  # no size for its type
                self.assertEqual(got, json.loads(run.stdout))

    def test_types(self):
        r, n = opened(os.path.join(FIXTURES, "modern.circle"), "ns+circle:/ggml")
        v = dict(r.store.node(n).value.pairs)
        self.assertEqual((v["dtype"], v["circle_type"], v["nbytes"]), ("Q4_0", -2, 18))
        r, n = opened(os.path.join(FIXTURES, "modern.circle"), "ns+circle:/mx")
        v = dict(r.store.node(n).value.pairs)
        self.assertEqual((v.get("dtype"), v["circle_type"], v["nbytes"]), (None, -6, None))


if __name__ == "__main__":
    unittest.main()
