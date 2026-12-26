"""The flatbuffers profiles for MNN, TOSA and JAX exports: the same tree as the current pparse gives (read only, in its own process)."""

import json
import os
import struct
import subprocess
import sys
import unittest

from tests.test_formats import both, errors, opened
from tests.test_truncation import FIXTURES

OLD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "thirdparty_pparse", "src"))
OLD_SCRIPT = """
import importlib, json, sys
import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.fbs import root_table
def plain(v):
    while isinstance(v, pparse.Node):
        v = v.value
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return {"bytes": len(v)} if isinstance(v, (bytes, bytearray, memoryview)) else v
module, name = sys.argv[1].split(":")
view = getattr(importlib.import_module("thirdparty.pparse.view." + module), name)().open_fpath(sys.argv[2])
print(json.dumps(plain(view._table() if module == "jax_export" else view._model() if module == "mslite" else root_table(view))))
"""
#: Fixture: its profile, and the view of the current pparse.
FILES = {"tiny.mnn": ("mnn", "mnn:MNN"), "conv2d.tosa": ("tosa", "tosa:Tosa"), "fc_v0.80.tosa": ("tosa-v0", "tosa:Tosa"), "float32.jax": ("jax-export", "jax_export:JaxExport"),
         "classic.circle": ("circle", "circle:Circle"), "modern.circle": ("circle", "circle:Circle"), "mslite/msl1.ms": ("mslite-1", "mslite:Mslite"), "mslite/msl2.ms": ("mslite", "mslite:Mslite"), "mslite/msl2_v13.ms": ("mslite", "mslite:Mslite"),
         "small.armnn": ("armnn", "armnn:Armnn"), "tiny.kgraph": ("kann", "kann:Kann"),
         **{"executorch/%s.pte" % n: ("executorch", "executorch:ExecuTorch") for n in ("graph", "inline", "segment", "delegate")}}


def number(v):
    return struct.unpack(">f" if v.width == 32 else ">d", v.bits.to_bytes(v.width // 8, "big"))[0] if hasattr(v, "bits") else v


def plain(r, n):
    """As the current pparse shows it: a union is in the field for its type, and vectors of bytes are only counted here."""
    kind, node = r.store.kind_of(n), r.store.node(n)
    kids = r.store.children(n)
    if kind == "object":
        out = {r.store.node(m).value: plain(r, r.store.children(m)[0]) for m in kids if r.store.kind_of(m) == "member"}
        for k in [k for k in out if k + "_type" in out]:
            out[k + "_type"] = out.pop(k)
        return out
    if kind == "array":
        return [plain(r, c) for c in kids]
    if kind == "bytes":
        return {"bytes": node.span.length}
    return [number(v) for v in node.value] if isinstance(node.value, (list, tuple)) else number(node.value)


def like(new, old):
    """``old`` with its lists of bytes counted where ``new`` has them so."""
    if isinstance(new, dict) and set(new) == {"bytes"} and isinstance(old, list):
        return {"bytes": len(old)}
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: like(new.get(k), v) for k, v in old.items()}
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        return [like(a, b) for a, b in zip(new, old)]
    return old


class Profiles(unittest.TestCase):
    def test_same_tree_as_the_current_pparse(self):
        for name, (profile, view) in FILES.items():
            with self.subTest(name):
                path = os.path.join(FIXTURES, name)
                run = subprocess.run([sys.executable, "-P", "-c", OLD_SCRIPT, view, path], capture_output=True, env=dict(os.environ, PYTHONPATH=OLD), timeout=100)
                if run.returncode:
                    self.skipTest("the current pparse cannot be used: " + run.stderr.decode()[-300:])
                r, n = opened(path, "ns+%s:" % profile)
                self.assertEqual(errors(r, n), [])
                new = plain(r, r.store.children(n)[0])
                self.assertEqual(new, like(new, json.loads(run.stdout)))
                self.assertTrue(new)

    def test_paths(self):
        for name, part, value in (("tiny.mnn", "ns+mnn:/oplists/2/name", "conv"), ("fc_v0.80.tosa", "ns+tosa-v0:/version/_minor", 80), ("float32.jax", "ns+jax-export:/platforms/0", "cpu")):
            r, n = opened(os.path.join(FIXTURES, name), part)
            self.assertEqual(r.store.node(n).value, value)

    def test_both_hosts(self):
        both(self, [], [os.path.join(FIXTURES, n) for n in FILES], whole=True)


if __name__ == "__main__":
    unittest.main()
