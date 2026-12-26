"""The text models of LightGBM: against the current pparse, cut and damaged files."""

import unittest

from tests.old import asked
from tests.test_chips import Chips, data
from tests.test_exports import damage, there
from tests.test_formats import both

PATHS = there("lightgbm", "regression.txt", "multiclass.txt", "categorical.txt", "linear.txt")
OLD = """
def ask(p):
    from thirdparty.pparse.view.lightgbm import LightGbm
    v = LightGbm().open_fpath(p)
    root = {k: x for k, x in v.root_node()._value.items() if k not in ("regions", "trees")}
    return {"root": root, "trees": v.trees()}
"""


class LightGbm(Chips):
    def test_against_the_current_pparse(self):
        for path, old in zip(PATHS, asked(self, OLD, *PATHS)):
            root, parts = self.whole(path, "lightgbm")
            want = dict(old["root"])
            # What follows the trees is children of the root here, each with its place.
            after = {k: want.pop(k) for k in ("feature_importances", "parameters", "parser", "pandas_categorical") if k in want}
            self.assertEqual(root, want, path)
            trees = len(want["tree_sizes"])
            self.assertEqual([p[0] for p in parts[:trees]], ["tree"] * trees, path)
            # The arrays are members of the tree's one object, each spanning its words (ns+lightgbm:/3/threshold).
            raw = data(path)
            merged = []
            for kind, value, span, (inside,) in parts[:trees]:
                self.assertEqual(inside[:3], ("object", None, span), path)
                arrays = {}
                for member, key, _, ((leaf, numbers, (offset, length), _),) in inside[3]:
                    self.assertEqual((member, leaf), ("member", "list"), path)
                    self.assertEqual(raw[offset - len(key) - 1 : offset + length + 1], key.encode() + b"=" + raw[offset : offset + length] + b"\n", path)
                    arrays[key] = numbers
                merged.append(dict(value, **arrays))
            self.assertEqual(merged, old["trees"], path)
            self.assertEqual({p[0]: p[1] for p in parts[trees:]}, after, path)
            raw = data(path)
            for kind, _, (offset, length), _ in parts[trees:]:
                block = raw[offset : offset + length]
                self.assertTrue(block.startswith(kind.encode()) and block.endswith(b"\n"), (path, kind, block[:40]))
            # The trees tile the part that tree_sizes says, from trees_offset.
            at = root["trees_offset"]
            for (_, _, span, _), size in zip(parts, root["tree_sizes"]):
                self.assertEqual(span, (at, size), path)
                at += size

    def test_damaged(self):
        for path in PATHS:
            damage(self, path, "ns+lightgbm:", 5)
        b = data(PATHS[0])
        self.assertEqual(self.message(b.replace(b"tree\n", b"Tree\n", 1), "lightgbm"), "it is not a text model of LightGBM: the first line is not 'tree'")
        self.assertEqual(self.message(b.replace(b"tree_sizes=", b"tree_sizez=", 1), "lightgbm"), "the header has no tree_sizes or no max_feature_idx")
        self.assertEqual(self.message(b.replace(b"\nTree=1", b"\nTree=x", 1), "lightgbm"), "a number of the model is not one")
        self.assertEqual(self.message(b.replace(b"end of trees", b"end of treez", 1), "lightgbm"), "'end of trees' is not where tree_sizes says the trees end")
        self.assertEqual(self.message(b.replace(b"leaf_value=", b"leaf_vaxue=", 1), "lightgbm"), "a tree has no num_leaves or no leaf_value")
        cut = b.index(b"end of parameters")
        self.assertEqual(self.message(b[:cut], "lightgbm", "truncated"), "the file ends before the model does")
        self.assertEqual(self.message(b[:-1], "lightgbm", "truncated"), "the file ends before the model does")
        self.assertEqual(self.message(b[:200], "lightgbm", "truncated"), "the file ends before the model does")

    def test_both_hosts(self):
        both(self, ["ns+lightgbm:"], PATHS, whole=True)
        # An array of a tree by its path: the position of the tree among the root's children, then the key.
        both(self, ["ns+lightgbm:/1/threshold"], PATHS)


if __name__ == "__main__":
    unittest.main()
