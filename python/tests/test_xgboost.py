"""The binary models of XGBoost before 3.1: against the current pparse, and damaged files."""

import struct
import unittest

from tests.old import asked
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both

NAMES = ("gbtree.model", "dart.model", "gblinear.model", "multiclass.model")
PATHS = there("xgboost", *NAMES)
OLD = """
def ask(p):
    from thirdparty.pparse.view.xgboost import Xgboost
    v = Xgboost().open_fpath(p)
    root = {k: x for k, x in v.root_node()._value.items() if k not in ("regions", "trees")}
    return {"root": root, "regions": [[r["name"], r["offset"], r["length"]] for r in v.regions()]}
"""
FIELDS = ("format", "param", "objective", "booster")


class Xgboost(Chips):
    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            root, parts = self.whole(path, "xgboost")
            want = old["root"]
            self.assertEqual(root, {k: want[k] for k in FIELDS}, path)
            regions, info, attributes = [], {}, {}
            for kind, value, span, children in parts:
                if kind == "tree":
                    i = value["index"]
                    regions += [["tree%d parameters" % i, *children[0][2]], ["tree%d nodes" % i, *children[1][2]], ["tree%d statistics" % i, *children[2][2]]]
                    self.assertEqual(value["num_nodes"], children[1][1]["count"], path)
                    continue
                name = {"learner": "learner parameters", "gbtree": "gbtree parameters", "gblinear": "gblinear parameters", "tensor": "weights", "tree_info": "tree_info", "attributes": "attribute count"}.get(kind)
                if kind == "attribute":
                    name = "attribute " + value["name"]
                    attributes[value["name"]] = value["value"]
                regions.append([name, *span])
                if kind == "gbtree":
                    self.assertEqual(value, want["gbtree_param"], path)
                if kind == "tree_info":
                    info = value
                if kind == "tensor":
                    self.assertEqual((span[0], value["shape"]), (want["weights"]["offset"], [want["weights"]["count"]]), path)
            self.assertEqual(regions, old["regions"], path)
            self.assertEqual(attributes, want["attributes"], path)
            if "tree_info" in want:
                self.assertEqual(info.get("groups"), want["tree_info"], path)
                self.assertEqual(info.get("weight_drop"), want.get("weight_drop"), path)

    def test_damaged(self):
        # Every byte of two; the others are more of the same records.
        for path, step in zip(PATHS, (1, 7, 1, 7)):
            damage(self, path, "ns+xgboost:", step)
        b = data(PATHS[0])
        header = 4 + 136 + 8 + len("binary:logistic") + 8 + len("gbtree")

        def put(at, value, fmt="<i"):
            c = bytearray(b)
            struct.pack_into(fmt, c, at, value)
            return bytes(c)

        self.assertEqual(self.message(put(header + 160 + 4, 1 << 30), "xgboost", "truncated"), "the file ends before what the model says")
        self.assertEqual(self.message(put(header + 160 + 4, 0), "xgboost"), "a tree has a number of nodes that it cannot have")
        self.assertEqual(self.message(put(header, -1), "xgboost"), "the number of trees is less than zero")
        self.assertEqual(self.message(b.replace(b"\x06\0\0\0\0\0\0\0gbtree", b"\x06\0\0\0\0\0\0\0gbtrex"), "xgboost", "unsupported"), "the booster is of a kind that is not known")
        self.assertEqual(self.message(put(1137 + 8, 1 << 40, "<Q"), "xgboost"), "a list is longer than it can be")
        self.assertEqual(self.message(put(1153, 1 << 40, "<Q"), "xgboost"), "a text is longer than it can be")
        d = bytearray(data(PATHS[1]))
        struct.pack_into("<Q", d, 1535 + 12, 2)
        self.assertEqual(self.message(bytes(d), "xgboost"), "a dart booster does not have a weight for each tree")
        self.assertEqual(self.message(b"bs64" + bytes(300), "xgboost", "unsupported"), "the model is in base64, which XGBoost has not read since 1.0")
        self.assertEqual(self.message(b"binf" + bytes(300), "xgboost"), "it does not begin as a binary XGBoost model")
        self.assertEqual(self.message(b[:100], "xgboost", "truncated"), "the file ends before what the model says")

    def test_both_hosts(self):
        both(self, ["ns+xgboost:"], PATHS, whole=True)


if __name__ == "__main__":
    unittest.main()
