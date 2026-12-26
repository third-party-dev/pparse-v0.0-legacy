"""The spike of declarative layouts (yannt-0fu5): the HEF parser re-expressed as a descriptor
(tools/layout/hef.layout.json) and run by the prototype interpreter (tools/layout/layout.py) gives the same root value
and parts as the plugin, on every HEF fixture and on every cut and damaged copy of one."""

import json
import os
import sys
import unittest

from tests.test_truncation import FIXTURES, parse
from thirdparty.pparse.cbor import PairMap

TOOLS = os.path.join(FIXTURES, "..", "tools", "layout")
sys.path.insert(0, TOOLS)
import layout  # noqa: E402

with open(os.path.join(TOOLS, "hef.layout.json")) as f:
    HEF = json.load(f)


def pv(pairs):
    """A (name, value) list as the Python host shows a map value."""
    return repr(PairMap(tuple(pairs))) if pairs is not None else repr(None)


class Hef(unittest.TestCase):
    FILES = ["hailo/v0.hef", "hailo/v1.hef", "hailo/v2.hef", "hailo/v3.hef", "hailo/graph.hef"]

    def same(self, data, where):
        t, state = parse("hef", data)
        try:
            root, parts = layout.read(HEF, data)
        except layout.Stop as s:
            # The plugin stops too: no part is added, and a header it does not know still gives its root.
            self.assertTrue(t.cut, "%s: the descriptor stops (%s), the plugin does not" % (where, s.message))
            self.assertEqual([c for c in t.children], [], where)
            if s.root is not None:
                self.assertEqual(t.value, pv(s.root), where)
            return "stop"
        self.assertFalse(t.cut, "%s: the plugin stops, the descriptor does not" % where)
        self.assertEqual(t.value, pv(root), where)
        got = [(c.kind, c.span.offset, c.span.length, c.value) for c in t.children]
        self.assertEqual(got, [(k, at, size, pv(v)) for k, at, size, v, _ in parts], where)
        opened = [bool(c.children) for c in t.children]
        self.assertEqual(opened, [o is not None for *_, o in parts], where)
        return "same"

    def test_the_fixtures(self):
        for name in self.FILES:
            with open(os.path.join(FIXTURES, name), "rb") as f:
                data = f.read()
            with self.subTest(name=name):
                self.assertEqual(self.same(data, name), "same")

    def test_cut_and_damaged(self):
        outcomes = set()
        for name in ("hailo/v1.hef", "hailo/v3.hef"):
            with open(os.path.join(FIXTURES, name), "rb") as f:
                data = f.read()
            for n in range(0, min(len(data), 120)):
                outcomes.add(self.same(data[:n], "%s cut at %d" % (name, n)))
            for at in range(4, 40):
                for b in (0x00, 0x07, 0xFF):
                    d = bytearray(data)
                    d[at] = b
                    outcomes.add(self.same(bytes(d), "%s byte %d = %d" % (name, at, b)))
        self.assertEqual(outcomes, {"same", "stop"})


if __name__ == "__main__":
    unittest.main()
