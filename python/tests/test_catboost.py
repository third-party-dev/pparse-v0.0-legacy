"""The native models of CatBoost: against the current pparse, and damaged files."""

import struct
import unittest

from tests.old import asked
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both, opened

PATHS = there("catboost", "categorical.cbm", "regression.cbm", "multiclass.cbm", "lossguide.cbm")
OLD = """
def ask(p):
    from thirdparty.pparse.view.catboost import CatBoost
    v = CatBoost().open_fpath(p)
    root = {k: x for k, x in v.root_node()._value.items() if k not in ("core", "ctr_tables", "regions")}
    tensors = {t["name"]: [t["offset"], t["nbytes"]] for t in v.tensors()}
    meta = v.metadata()
    return {"root": root, "tensors": tensors, "format_version": meta["format_version"], "info": meta["info"], "ctr": len(v.root_node()._value["ctr_tables"])}
"""


def members(kids):
    """A table's fields: name -> (kind, value, span, children) of the value."""
    return {k[1]: k[3][0] for k in kids if k[0] == "member" and k[3]}


class CatBoost(Chips):
    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            root, parts = self.whole(path, "catboost")
            self.assertEqual(root, old["root"], path)
            kinds = [p[0] for p in parts]
            self.assertEqual(kinds, ["header", "core"] + (["ctr_tables"] + ["ctr"] * old["ctr"] if old["ctr"] else []), path)
            core = members(parts[1][3][0][3][0][3])
            self.assertEqual(core["FormatVersion"][1], old["format_version"], path)
            raw = data(path)
            # A long text is only its place.
            text = lambda v: v[1] if v[1] is not None else raw[v[2][0] : sum(v[2])].decode()  # noqa: E731
            self.assertEqual({text(members(e[3])["Key"]): text(members(e[3])["Value"]) for e in core["InfoMap"][3]}, old["info"], path)
            trees = members(core["ModelTrees"][3])
            found = {k: list(v[2]) for k, v in trees.items() if v[0] == "vector" and v[2] and k in old["tensors"]}
            for i, feature in enumerate(trees["FloatFeatures"][3]):
                borders = members(feature[3]).get("Borders")
                if borders is not None:
                    found["float_feature%d.borders" % i] = list(borders[2])
            self.assertEqual(found, old["tensors"], path)
            for table in parts[3:]:
                self.assertEqual(table[3][0][0], "node", path)
                self.assertIn("IndexHashRaw", members(table[3][0][3][0][3]), path)

    def test_damaged(self):
        # Every 7th byte of the first (the core is FlatBuffers, which its own tests damage), every 31st of the others.
        for path, step in zip(PATHS, (7, 31, 31, 31)):
            damage(self, path, "ns+catboost:", step)
        # And every byte of the header, of the root table and of the CTR part's sizes.
        b = data(PATHS[0])
        for i in [*range(0, 40), *range(7120, 7150)]:
            opened(self.file(b[:i] + bytes([b[i] ^ 0xFF]) + b[i + 1 :], "a.x"), "ns+catboost:")
        b = data(PATHS[0])
        self.assertEqual(self.message(b[:4] + struct.pack("<I", 9999), "catboost", "truncated"), "the file ends before what the model says")
        self.assertEqual(self.message(b[:4] + struct.pack("<I", 4) + bytes(8), "catboost"), "the core is too short to be a FlatBuffers buffer")
        self.assertEqual(self.message(b[:7128] + struct.pack("<I", 1 << 30), "catboost"), "a list is longer than it can be")
        self.assertEqual(self.message(b[:7132] + struct.pack("<I", 3) + bytes(8), "catboost"), "a table is too short to be a FlatBuffers buffer")
        self.assertEqual(self.message(b[:7132] + struct.pack("<I", 9999), "catboost", "truncated"), "the file ends before what the model says")
        self.assertEqual(self.message(b"CBM2" + b[4:], "catboost"), "it does not begin as a CatBoost model")
        c = bytearray(b)
        struct.pack_into("<I", c, 8, 1 << 20)
        self.assertEqual(self.message(bytes(c), "catboost"), "the core does not say which parts follow it")

    def test_both_hosts(self):
        both(self, ["ns+catboost:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
