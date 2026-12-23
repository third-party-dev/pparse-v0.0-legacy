"""LightGBM text models: header, per-tree arrays, forest graph and provenance."""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.lazy.lightgbm.state import FLOAT_ARRAYS, INT_ARRAYS
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.forest import tree_node

MISSING = ("None", "Zero", "NaN")


class LightGbm(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.lightgbm"
    RESULT_KEY = "lightgbm"
    DEFAULT_NAME = "unnamed.txt"

    def header(self) -> Dict[str, Any]:
        return dict(self.root_node().value.get("header", {}))

    def feature_names(self) -> List[str]:
        return self.header().get("feature_names", "").split(" ")

    def trees(self) -> List[Dict[str, Any]]:
        return [node.value for node in self.root_node().value.get("trees", []) if node.is_complete()]

    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        header = self.header()
        found = dict(version=value.get("version"), objective=header.get("objective"), feature_infos=header.get("feature_infos"))
        for key in ("parameters", "feature_importances", "pandas_categorical"):
            if key in value:
                found[key] = value[key]
        return found

    def regions(self) -> List[Dict[str, Any]]:
        return []  # every byte is part of a parsed line

    def tensors(self) -> List[Dict[str, Any]]:
        """One record per per-tree numeric array. The file stores text, so there is no binary extent."""
        records = []
        for number, tree in enumerate(self.trees()):
            for key in INT_ARRAYS + FLOAT_ARRAYS:
                if key in tree:
                    dtype = "F64" if key in FLOAT_ARRAYS else "I8" if key == "decision_type" else "I32"
                    values = tree[key]
                    records.append(
                        dict(name=f"tree{number}.{key}", type=dtype, shape=[len(values)], nbytes=None, values=values)
                    )
        return records

    def graph(self) -> Dict[str, Any]:
        header = self.header()
        names = self.feature_names()
        classes = int(header.get("num_tree_per_iteration", header.get("num_class", 1)) or 1)
        nodes, errors = [], []
        for number, tree in enumerate(self.trees()):
            splits = []
            count = tree["num_leaves"] - 1
            arrays = [tree.get(k, []) for k in ("split_feature", "threshold", "decision_type", "left_child", "right_child")]
            if count < 0 or any(len(a) != count for a in arrays) or len(tree["leaf_value"]) != tree["num_leaves"]:
                errors.append(f"tree {number}: array lengths do not match num_leaves")
                continue
            for feature, threshold, decision, left, right in zip(*arrays):
                if not 0 <= feature < len(names):
                    errors.append(f"tree {number}: feature index {feature} out of range")
                    feature = None
                split = dict(
                    feature=names[feature] if feature is not None else "?",
                    children=[(child < 0, ~child if child < 0 else child) for child in (left, right)],
                    default_left=bool(decision & 2),
                    missing=MISSING[(decision >> 2) & 3] if (decision >> 2) & 3 < 3 else "?",
                )
                if decision & 1:
                    split.update(decision="==", categories=self._categories(tree, threshold, errors, number))
                else:
                    split.update(decision="<=", threshold=threshold)
                splits.append(split)
            node = tree_node(number, f"score{number % max(classes, 1)}", splits, tree["leaf_value"], errors)
            node["attributes"]["shrinkage"] = tree.get("shrinkage")
            if tree.get("is_linear"):
                node["attributes"]["linear"] = {k: tree.get(k) for k in ("leaf_const", "num_features", "leaf_features", "leaf_coeff")}
            nodes.append(node)
        return dict(nodes=nodes, edges=[], inputs=names, outputs=[f"score{i}" for i in range(classes)], errors=errors)

    @staticmethod
    def _categories(tree: Dict[str, Any], threshold: float, errors: List[str], number: int) -> List[int]:
        """A categorical split's threshold indexes a bitset in ``cat_threshold`` (32-bit words)."""
        bounds, words = tree.get("cat_boundaries", []), tree.get("cat_threshold", [])
        which = int(threshold) if 0 <= threshold < len(bounds) else -1
        if not (0 <= which < len(bounds) - 1 and 0 <= bounds[which] <= bounds[which + 1] <= len(words)):
            errors.append(f"tree {number}: categorical split outside cat_boundaries")
            return []
        chosen = words[bounds[which] : bounds[which + 1]]
        return [i * 32 + bit for i, word in enumerate(chosen) for bit in range(32) if word >> bit & 1]
