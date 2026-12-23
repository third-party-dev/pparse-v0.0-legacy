"""XGBoost models: per-tree arrays, the forest graph and provenance, whatever the encoding."""

from __future__ import annotations

import struct
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xgboost.state import NODE_SIZE, STAT_SIZE
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.forest import tree_node
from thirdparty.pparse.view.ubjson import Ubjson

UBJ_TYPES = {"int8": "I8", "uint8": "U8", "int16": "I16", "int32": "I32", "int64": "I64", "float32": "F32", "float64": "F64"}
FORMATS = {"F32": "f", "I32": "i", "U32": "I", "F64": "d", "I64": "q", "U8": "B", "I8": "b", "I16": "h"}
# Arrays of a JSON tree and their type (tree_model.cc RegTree::SaveModel).
TREE_ARRAYS = {
    "base_weights": "F32", "loss_changes": "F32", "sum_hessian": "F32", "split_conditions": "F32", "leaf_weights": "F32",
    "left_children": "I32", "right_children": "I32", "parents": "I32", "split_indices": "I32", "default_left": "U8", "split_type": "U8",
    "categories": "I32", "categories_nodes": "I32", "categories_segments": "I64", "categories_sizes": "I64",
}  # fmt: skip
# Columns of the binary records: name -> (type, offset in the record, base, record size).
COLUMNS = {
    "parents": ("I32", 0, "nodes_offset", NODE_SIZE), "left_children": ("I32", 4, "nodes_offset", NODE_SIZE),
    "right_children": ("I32", 8, "nodes_offset", NODE_SIZE), "split_indices": ("U32", 12, "nodes_offset", NODE_SIZE),
    "split_conditions": ("F32", 16, "nodes_offset", NODE_SIZE), "loss_changes": ("F32", 0, "stats_offset", STAT_SIZE),
    "sum_hessian": ("F32", 4, "stats_offset", STAT_SIZE), "base_weights": ("F32", 8, "stats_offset", STAT_SIZE),
}  # fmt: skip
Nodes = Dict[int, Dict[str, Any]]


def _unwrap(value: Any) -> Any:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def _get(value: Any, *path: str) -> Any:
    for key in path:
        value = _unwrap(value)
        value = value.get(key) if isinstance(value, dict) else None
    return _unwrap(value)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Xgboost(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.xgboost"
    RESULT_KEY = "xgboost"
    DEFAULT_NAME = "model.ubj"

    @property
    def format(self) -> Optional[str]:
        return self.root_node().value.get("format")

    # ----- document access (JSON and UBJSON) -----
    def _document(self) -> Dict[str, Any]:
        document = _unwrap(self.root_node().value.get("document"))
        if self.format == "ubjson":
            document = _unwrap(document[0]) if document else None
        if isinstance(document, dict) and "Model" in document:  # the memory snapshot in pickles: {Config, Model}
            document = _unwrap(document["Model"])
        return document if isinstance(document, dict) else {}

    def _learner(self) -> Dict[str, Any]:
        learner = _unwrap(self._document().get("learner"))
        return learner if isinstance(learner, dict) else {}

    def _values(self, item: Any) -> List[Any]:
        """The numbers of an array, packed or not."""
        if isinstance(item, pparse.Node) and self.format == "ubjson" and item.ctx().kind == "typed":
            return Ubjson(extraction=self._extraction).decode(item)
        item = _unwrap(item)
        return [_unwrap(entry) for entry in item] if isinstance(item, list) else []

    def _plain(self, item: Any) -> Any:
        """A small parsed value (parameters, attributes) without nodes."""
        box: List[Any] = [None]
        work: List[Tuple[Any, Any, Any]] = [(item, box, 0)]
        while work:
            source, target, key = work.pop()
            if isinstance(source, pparse.Node) and self.format == "ubjson" and source.ctx().kind == "typed":
                target[key] = self._values(source)
                continue
            value = _unwrap(source)
            if isinstance(value, dict):
                target[key] = copy = dict.fromkeys(value)
                work.extend((entry, copy, name) for name, entry in value.items())
            elif isinstance(value, list):
                target[key] = copy = [None] * len(value)
                work.extend((entry, copy, index) for index, entry in enumerate(value))
            else:
                target[key] = value
        return box[0]

    def _booster(self) -> Tuple[Optional[str], Dict[str, Any], Dict[str, Any]]:
        """``(name, model, object that may hold weight_drop)``; dart nests a gbtree."""
        outer = _unwrap(self._learner().get("gradient_booster")) or {}
        name = _unwrap(outer.get("name"))
        inner = _unwrap(outer.get("gbtree")) if name == "dart" and "gbtree" in outer else outer
        model = _unwrap(inner.get("model")) if isinstance(inner, dict) else None
        return name, model if isinstance(model, dict) else {}, outer

    # ----- provenance -----
    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        found: Dict[str, Any] = dict(format=self.format)
        if self.format == "binary" and "param" in value:
            param = value["param"]
            found.update(
                version=[param["major_version"], param["minor_version"]], booster=value["booster"], objective=dict(name=value["objective"]),
                param=dict(param), attributes=dict(value.get("attributes", {})),
            )
        elif self.format in ("json", "ubjson"):
            learner = self._learner()
            found.update(
                version=self._plain(self._document().get("version")), booster=self._booster()[0],
                objective=self._plain(learner.get("objective")), param=self._plain(learner.get("learner_model_param")),
                attributes=self._plain(learner.get("attributes")), feature_names=self._plain(learner.get("feature_names")),
                feature_types=self._plain(learner.get("feature_types")),
            )
        return found

    def feature_names(self) -> List[str]:
        """Stored names, else ``f0``, ``f1``, ... as XGBoost shows them; for a dump, the names it uses."""
        if self.format == "text":
            return list(dict.fromkeys(n["feature"] for tree in self.root_node().value.get("trees", []) for n in tree["nodes"] if "feature" in n))
        info = self.metadata()
        if info.get("feature_names"):
            return [str(name) for name in info["feature_names"]]
        return [f"f{i}" for i in range(min(_int((info.get("param") or {}).get("num_feature")), 1 << 20))]

    # ----- arrays -----
    def tensors(self) -> List[Dict[str, Any]]:
        """Every stored array. ``offset`` is ``None`` for text; ``stride`` is set for columns of binary records."""
        value = self.root_node().value
        records: List[Dict[str, Any]] = []

        def add(name: str, dtype: Optional[str], count: int, offset: Optional[int], nbytes: Optional[int], **more: Any) -> None:
            records.append(dict(name=name, type=dtype, shape=[count], offset=offset, nbytes=nbytes, errors=[], **more))

        if self.format == "ubjson" and "document" in value:
            start = SourceWindow(self._extraction).start
            for array in Ubjson(extraction=self._extraction).typed_arrays():
                name = ".".join(str(part) for part in array.path[1:])
                add(name, UBJ_TYPES.get(array.dtype), array.count, array.offset - start, array.length, byte_order="big")
        elif self.format == "json":
            _name, model, _outer = self._booster()
            for index, tree in enumerate(_unwrap(model.get("trees")) or []):
                tree = _unwrap(tree)
                for key, dtype in TREE_ARRAYS.items():
                    if isinstance(tree, dict) and key in tree:
                        values = self._values(tree[key])
                        add(f"learner.gradient_booster.model.trees.{index}.{key}", dtype, len(values), None, None, values=values)
            if "weights" in model:
                values = self._values(model["weights"])
                add("learner.gradient_booster.model.weights", "F32", len(values), None, None, values=values)
        elif self.format == "binary":
            for index, tree in enumerate(value.get("trees", [])):
                for key, (dtype, at, base, size) in COLUMNS.items():
                    count = tree["num_nodes"]
                    add(f"trees.{index}.{key}", dtype, count, tree[base] + at, 4 * count, stride=size, byte_order="little")
            if "weights" in value:
                place = value["weights"]
                add("weights", "F32", place["count"], place["offset"], 4 * place["count"], byte_order="little")
        return records

    def tensor_values(self, tensor: Dict[str, Any]) -> List[Any]:
        if "values" in tensor:
            return list(tensor["values"])
        code = FORMATS[tensor["type"]]
        size, count = struct.calcsize(code), tensor["shape"][0]
        stride = tensor.get("stride", size)
        window = SourceWindow(self._extraction)
        raw = window.read(window.start + tensor["offset"], stride * (count - 1) + size if count else 0)
        order = ">" if tensor["byte_order"] == "big" else "<"
        if stride == size:
            return list(struct.unpack(f"{order}{count}{code}", raw))
        return [struct.unpack_from(order + code, raw, stride * i)[0] for i in range(count)]

    # ----- trees -----
    def _binary_nodes(self, tree: Dict[str, Any]) -> Nodes:
        window = SourceWindow(self._extraction)
        raw = window.read(window.start + tree["nodes_offset"], tree["num_nodes"] * NODE_SIZE)
        stats = window.read(window.start + tree["stats_offset"], tree["num_nodes"] * STAT_SIZE)
        nodes: Nodes = {}
        for index, (_parent, left, right, feature, value) in enumerate(struct.iter_unpack("<iiiIf", raw)):
            gain, cover = struct.unpack_from("<ff", stats, STAT_SIZE * index)
            if left == -1:
                nodes[index] = dict(leaf=value, cover=cover)
            else:
                nodes[index] = dict(
                    feature=feature & 0x7FFFFFFF, threshold=value, left=left, right=right, default_left=bool(feature >> 31), gain=gain,
                    cover=cover,
                )
        return nodes

    def _document_nodes(self, tree: Any, errors: List[str], index: int) -> Nodes:
        tree = _unwrap(tree)
        if not isinstance(tree, dict):
            errors.append(f"tree {index}: not an object")
            return {}
        arrays = {key: self._values(tree[key]) for key in TREE_ARRAYS if key in tree}
        need = ("left_children", "right_children", "split_indices", "split_conditions", "default_left")
        count = len(arrays.get("left_children", []))
        if any(len(arrays.get(key, [])) != count for key in need) or not count:
            errors.append(f"tree {index}: node arrays are missing or differ in length")
            return {}
        width = _int(_get(tree, "tree_param", "size_leaf_vector"), 1)
        vectors, base = arrays.get("leaf_weights"), arrays.get("base_weights", [])
        categories: Dict[int, List[int]] = {}
        chosen = arrays.get("categories", [])
        places = (arrays.get(key, []) for key in ("categories_nodes", "categories_segments", "categories_sizes"))
        for number, start, size in zip(*places):
            if not 0 <= start <= start + size <= len(chosen):
                errors.append(f"tree {index}: categories of node {number} out of range")
                continue
            categories[number] = chosen[start : start + size]
        kinds = arrays.get("split_type", [])
        nodes: Nodes = {}
        for number in range(count):
            left, right = arrays["left_children"][number], arrays["right_children"][number]
            entry: Dict[str, Any] = {}
            if left == -1:
                entry["leaf"] = arrays["split_conditions"][number]
                if width > 1:
                    # Since 3.1 a leaf's right child numbers its vector; before, base_weights holds one per node.
                    source, place = (vectors, right) if vectors is not None else (base, number)
                    vector = source[place * width : (place + 1) * width] if place >= 0 else []
                    if len(vector) != width:
                        errors.append(f"tree {index}: leaf vector of node {number} out of range")
                    entry["leaf"] = vector
            else:
                entry.update(feature=arrays["split_indices"][number], left=left, right=right, default_left=bool(arrays["default_left"][number]))
                if number < len(kinds) and kinds[number] == 1:
                    entry["categories"] = categories.get(number, [])
                else:
                    entry["threshold"] = arrays["split_conditions"][number]
            for key, name in (("loss_changes", "gain"), ("sum_hessian", "cover")):
                if len(arrays.get(key, [])) == count:
                    entry[name] = arrays[key][number]
            nodes[number] = entry
        return nodes

    @staticmethod
    def _text_nodes(tree: Dict[str, Any]) -> Nodes:
        nodes: Nodes = {}
        for item in tree["nodes"]:
            entry = {key: item[key] for key in ("leaf", "feature", "threshold", "categories", "gain", "cover") if key in item}
            if "leaf" not in item:
                # "yes" is the left child, except that a category set names the right one.
                swap = "categories" in item
                left, right = (item["no"], item["yes"]) if swap else (item["yes"], item["no"])
                entry.update(left=left, right=right, default_left=item["missing"] == left)
            nodes[item["id"]] = entry
        return nodes

    def trees(self, errors: Optional[List[str]] = None) -> Iterator[Tuple[int, Nodes]]:
        """``(output group, nodes by id)`` per tree. A row goes left when ``value < threshold``, or when it is not in ``categories``."""
        problems = [] if errors is None else errors
        value = self.root_node().value
        if self.format == "text":
            for tree in value.get("trees", []):
                yield 0, self._text_nodes(tree)
        elif self.format == "binary":
            groups = value.get("tree_info", [])
            for index, tree in enumerate(value.get("trees", [])):
                yield groups[index] if index < len(groups) else 0, self._binary_nodes(tree)
        else:
            _name, model, _outer = self._booster()
            groups = self._values(model.get("tree_info"))
            for index, tree in enumerate(_unwrap(model.get("trees")) or []):
                yield groups[index] if index < len(groups) else 0, self._document_nodes(tree, problems, index)

    def tree_weights(self) -> List[float]:
        """Weights of a dart booster, one per tree; empty otherwise."""
        if self.format == "binary":
            return list(self.root_node().value.get("weight_drop", []))
        _name, model, outer = self._booster() if self.format in ("json", "ubjson") else (None, {}, {})
        return self._values(outer.get("weight_drop", model.get("weight_drop")))

    def graph(self) -> Dict[str, Any]:
        """One node per tree (see ``view/forest.py``); a gblinear model is one ``Linear`` node."""
        errors: List[str] = []
        names = self.feature_names()
        weights = self.tree_weights()
        nodes, outputs = [], []
        for index, (group, entries) in enumerate(self.trees(errors)):
            output = f"score{group}"
            outputs.append(output)
            node = self._tree(index, output, entries, names, errors)
            if index < len(weights):
                node["attributes"]["weight"] = weights[index]
            nodes.append(node)
        info = self.metadata()
        if info.get("booster") == "gblinear":
            weight = next((t for t in self.tensors() if t["name"].endswith("weights")), None)
            outputs = [f"score{i}" for i in range(max(1, _int(info["param"].get("num_class"))))]
            if weight and weight["shape"][0] != (len(names) + 1) * len(outputs):
                errors.append(f"{weight['shape'][0]} weights for {len(names)} features and {len(outputs)} outputs")
            nodes = [dict(index=0, name="gblinear", op_type="Linear", inputs=names, outputs=outputs, attributes=dict(weights=weight and weight["name"]))]
        return dict(nodes=nodes, edges=[], inputs=names, outputs=sorted(set(outputs)), errors=errors)

    @staticmethod
    def _tree(index: int, output: str, entries: Nodes, names: List[str], errors: List[str]) -> Dict[str, Any]:
        """Number splits and leaves from the root down; deleted nodes are never reached."""
        order = [0] if 0 in entries else []
        seen = set(order)
        for number in order:
            for side in ("left", "right"):
                child = entries[number].get(side)
                if child is None:
                    continue
                if child not in entries or child in seen:
                    errors.append(f"tree {index}: node {number} has an invalid {side} child {child}")
                    continue
                seen.add(child)
                order.append(child)
        split_ids = [n for n in order if "leaf" not in entries[n]]
        leaf_ids = [n for n in order if "leaf" in entries[n]]
        place = {n: (False, i) for i, n in enumerate(split_ids)}
        place.update({n: (True, i) for i, n in enumerate(leaf_ids)})
        splits = []
        for number in split_ids:
            entry = entries[number]
            feature = entry["feature"]
            if isinstance(feature, int):
                if feature >= len(names):
                    errors.append(f"tree {index}: feature index {feature} out of range")
                feature = names[feature] if feature < len(names) else "?"
            decision = dict(decision="not in", categories=entry["categories"]) if "categories" in entry else dict(decision="<", threshold=entry.get("threshold"))
            stats = {key: entry[key] for key in ("gain", "cover") if key in entry}
            children = [place.get(entry[side], (False, -1)) for side in ("left", "right")]
            splits.append(dict(feature=feature, children=children, node_id=number, default_left=entry["default_left"], **decision, **stats))
        node = tree_node(index, output, splits, [entries[n]["leaf"] for n in leaf_ids], errors)
        for item, number in zip(node["subgraph"]["nodes"][len(splits) :], leaf_ids):
            item["attributes"]["node_id"] = number
        node["attributes"]["unreachable_nodes"] = len(entries) - len(order)
        return node

    # ----- file map -----
    def regions(self) -> List[Dict[str, Any]]:
        value = self.root_node().value
        window = SourceWindow(self._extraction)
        size = window.remaining(window.start)
        if self.format in ("binary", "bs64"):
            return [dict(region, length=size if region["length"] is None else region["length"]) for region in value.get("regions", [])]
        if self.format == "ubjson" and size is not None:
            data = [
                dict(kind="data", name=t["name"], offset=t["offset"], length=t["nbytes"], evidence="E5") for t in self.tensors() if t["nbytes"]
            ]
            regions, at = [], 0
            for region in [*data, dict(offset=size, length=0)]:
                if region["offset"] > at:
                    regions.append(dict(kind="structure", name="UBJSON", offset=at, length=region["offset"] - at, evidence="E5"))
                if region["length"]:
                    regions.append(region)
                at = region["offset"] + region["length"]
            return regions
        return [dict(kind="structure", name=self.format, offset=0, length=size, evidence="E5")] if self.format else []

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
