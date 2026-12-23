"""CatBoost ``.cbm``: the tree ensemble (symmetric or not), features, leaf arrays and provenance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from thirdparty.pparse.lazy.catboost.state import plain
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.forest import tree_node

_ARRAYS = dict(
    LeafValues=("F64", 8), LeafWeights=("F64", 8), MultiBias=("F64", 8),
    TreeSplits=("I32", 4), TreeSizes=("I32", 4), TreeStartOffsets=("I32", 4), NonSymmetricNodeIdToLeafId=("U32", 4),
)


def _get(table: Any, key: str, default: Any = None) -> Any:
    value = plain(table).get(key)
    return default if value is None else plain(value)


def _list(table: Any, key: str) -> List[Any]:
    return [plain(item) for item in _get(table, key, [])]


class CatBoost(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.catboost"
    RESULT_KEY = "catboost"
    DEFAULT_NAME = "unnamed.cbm"

    def core(self) -> Any:
        return plain(plain(self.root_node().value["core"])["root_table"])

    def _trees(self) -> Any:
        return plain(_get(self.core(), "ModelTrees", {}))

    def metadata(self) -> Dict[str, Any]:
        core = self.core()
        info = {_get(entry, "Key"): _get(entry, "Value") for entry in _list(core, "InfoMap")}
        return dict(format_version=_get(core, "FormatVersion"), info=info, part_ids=list(self.root_node().value["part_ids"]))

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value["regions"]]

    def tensors(self) -> List[Dict[str, Any]]:
        """Numeric vectors of the core; ``offset`` is relative to the start of the file."""
        trees = self._trees()
        start = source_window(self._extraction)[1]
        records = []

        def add(name: str, table: Any, key: str, dtype: str, width: int) -> None:
            node = table.get(key)
            if node is None:
                return
            count = len(plain(node))
            records.append(
                dict(name=name, type=dtype, shape=[count], nbytes=count * width, offset=node.tell() + 4 - start, values=list(plain(node)))
            )

        for key, (dtype, width) in _ARRAYS.items():
            add(key, trees, key, dtype, width)
        for number, feature in enumerate(_list(trees, "FloatFeatures")):
            add(f"float_feature{number}.borders", feature, "Borders", "F32", 4)
        return records

    def features(self) -> List[Dict[str, Any]]:
        trees = self._trees()
        found = []
        for key, kind in (("FloatFeatures", "float"), ("CatFeatures", "categorical"), ("TextFeatures", "text"), ("EmbeddingFeatures", "embedding")):
            for feature in _list(trees, key):
                flat = _get(feature, "FlatIndex", -1)
                found.append(
                    dict(name=_get(feature, "FeatureId") or f"feature{flat}", kind=kind, index=_get(feature, "Index", -1), flat_index=flat)
                )
        return sorted(found, key=lambda f: f["flat_index"])

    def bin_features(self) -> List[Dict[str, Any]]:
        """The list ``TreeSplits`` indexes: float borders, estimated borders, one-hot values, CTR borders."""
        trees = self._trees()
        names = {(f["kind"], f["index"]): f["name"] for f in self.features()}
        found: List[Dict[str, Any]] = []
        for feature in _list(trees, "FloatFeatures"):
            index = _get(feature, "Index", -1)
            for border in _get(feature, "Borders", []):
                found.append(dict(type="float", feature=names.get(("float", index), "?"), index=index, decision=">", border=border))
        for feature in _list(trees, "EstimatedFeatures"):
            source = _get(feature, "SourceFeatureIndex", -1)
            for border in _get(feature, "Borders", []):
                found.append(dict(type="estimated", feature=f"estimated{source}", index=source, decision=">", border=border))
        for feature in _list(trees, "OneHotFeatures"):
            index = _get(feature, "Index", -1)
            for value in _get(feature, "Values", []):
                found.append(dict(type="one_hot", feature=names.get(("categorical", index), "?"), index=index, decision="==", value=value))
        for number, feature in enumerate(_list(trees, "CtrFeatures")):
            for border in _get(feature, "Borders", []):
                found.append(dict(type="ctr", feature=f"ctr{number}", index=number, decision=">", border=border))
        return found

    def graph(self) -> Dict[str, Any]:
        trees, errors, nodes = self._trees(), [], []
        bins = self.bin_features()
        dimension = max(_get(trees, "ApproxDimension", 1), 1)
        splits, sizes, starts = (list(_get(trees, key, [])) for key in ("TreeSplits", "TreeSizes", "TreeStartOffsets"))
        values = list(_get(trees, "LeafValues", []))
        steps = _list(trees, "NonSymmetricStepNodes")
        leaf_ids = list(_get(trees, "NonSymmetricNodeIdToLeafId", []))
        next_leaf = 0
        for number, (size, start) in enumerate(zip(sizes, starts)):
            if size < 0 or start < 0 or start + size > len(splits) or any(not 0 <= s < len(bins) for s in splits[start : start + size]):
                errors.append(f"tree {number}: splits out of range")
                continue
            chosen = [bins[s] for s in splits[start : start + size]]
            if not steps:
                if size > 30 or next_leaf + (dimension << size) > len(values):
                    errors.append(f"tree {number}: leaf values out of range")
                    continue
                count = dimension << size
                leaves = self._leaves(values, next_leaf, count, dimension)
                next_leaf += count
                nodes.append(
                    dict(
                        index=number, name=f"tree{number}", op_type="ObliviousTree",
                        inputs=list(dict.fromkeys(split["feature"] for split in chosen)), outputs=["score"],
                        # bit d of the leaf number is the result of splits[d]
                        attributes=dict(depth=size, splits=chosen, split_ids=splits[start : start + size], leaf_values=leaves),
                    )
                )
            else:
                node = self._nonsymmetric(number, chosen, start, steps, leaf_ids, values, dimension, errors)
                if node is not None:
                    nodes.append(node)
        attributes = dict(scale=_get(trees, "Scale", 1.0), bias=_get(trees, "Bias", 0.0), multi_bias=list(_get(trees, "MultiBias", [])))
        return dict(
            nodes=nodes, edges=[], inputs=[f["name"] for f in self.features()], outputs=["score"], errors=errors,
            attributes=dict(approx_dimension=dimension, **attributes),
        )

    @staticmethod
    def _leaves(values: List[float], start: int, count: int, dimension: int) -> List[Any]:
        chunk = values[start : start + count]
        return chunk if dimension == 1 else [chunk[i : i + dimension] for i in range(0, count, dimension)]

    def _nonsymmetric(
        self, number: int, chosen: List[Dict[str, Any]], start: int, steps: List[Any], leaf_ids: List[int],
        values: List[float], dimension: int, errors: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Node ``i`` goes ``right_diff`` ahead when its test holds, else ``left_diff``; a zero diff is the node's leaf."""
        size = len(chosen)
        if start + size > min(len(steps), len(leaf_ids)):
            errors.append(f"tree {number}: step nodes out of range")
            return None
        split_number: Dict[int, int] = {}
        leaves: List[Any] = []
        for local in range(size):
            step = steps[start + local]
            if step["LeftSubtreeDiff"] or step["RightSubtreeDiff"]:
                split_number[local] = len(split_number)

        def leaf(local: int) -> Any:
            at = leaf_ids[start + local]
            if not 0 <= at <= len(values) - dimension:
                errors.append(f"tree {number}: leaf id out of range")
                leaves.append(None)
            else:
                leaves.append(values[at] if dimension == 1 else values[at : at + dimension])
            return (True, len(leaves) - 1)

        splits = []
        for local, position in split_number.items():
            step, children = steps[start + local], []
            for key in ("LeftSubtreeDiff", "RightSubtreeDiff"):
                target = local + step[key]
                if not step[key]:
                    children.append(leaf(local))
                elif target in split_number:
                    children.append((False, split_number[target]))
                elif target < size:
                    children.append(leaf(target))
                else:
                    errors.append(f"tree {number}: step leaves the tree")
                    children.append((True, -1))
            split = {k: v for k, v in chosen[local].items() if k != "feature"}
            splits.append(dict(feature=chosen[local]["feature"], children=children, **split))
        if not split_number and size:
            leaf(0)
        return tree_node(number, "score", splits, leaves, errors)
