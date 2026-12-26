"""The IR files of Imagination's IMGDNN: against the current pparse, and damaged files."""

import unittest

from tests.old import asked
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both, opened

PATHS = there("imgdnn", "tiny.json", "tiny.params")
OLD = """
def ask(p):
    from thirdparty.pparse.view.imgdnn import Imgdnn
    v = Imgdnn().open_fpath(p)
    root = {k: x for k, x in v.root_node()._value.items() if k not in ("format", "child")}
    return {"root": root, "regions": [[r["kind"], r["offset"], r["length"]] for r in v.regions()]}
"""


class Imgdnn(Chips):
    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            root, parts = self.whole(path, "imgdnn")
            self.assertEqual(root, old["root"], path)
            self.assertEqual([k for k, _, _, _ in parts], ["header" if k == "known" else {"embedded:json": "arch", "embedded:tvm": "params"}[k] for k, _, _ in old["regions"]], path)
            self.assertEqual(parts[0][2], tuple(old["regions"][0][1:]), path)

    def test_the_body(self):
        """What follows the header is read as a file of its own would be."""
        for path, kind in zip(PATHS, ("ns+json:", "ns+tvm:")):
            r, n = opened(path, "ns+imgdnn:")
            body = r.store.children(r.store.children(n)[1])
            self.assertTrue(body, path)
            span = r.store.node(body[0]).span
            self.assertEqual((span.offset, span.length), (13, len(data(path)) - 13), path)

    def test_damaged(self):
        for path in PATHS:
            damage(self, path, "ns+imgdnn:", 1)
        b = data(PATHS[0])
        self.assertEqual(self.message(b"IMGDNN001x07\n{}", "imgdnn", "unsupported"), "the header is not that of an IR, and what follows it is not known")
        self.assertEqual(self.message(b[:13] + b"PK\x03\x04" + bytes(60), "imgdnn", "unsupported"), "what follows the header is neither the JSON of a graph nor parameters")
        self.assertEqual(self.message(b[:9], "imgdnn", "truncated"), "the file ends in its header or before its body")
        self.assertEqual(self.message(b"IMGDNX001007\n{}", "imgdnn"), "it does not begin as an IMGDNN file")

    def test_both_hosts(self):
        both(self, ["ns+imgdnn:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
