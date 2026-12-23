"""CNTK: parameters, operator list and graph for v2 (protobuf) and v1 (marker stream) models."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

# NDArrayView.DataType -> (dtype name, bytes)
_DTYPES = {1: ("F32", 4), 2: ("F64", 8), 4: ("F16", 2), 5: ("I8", 1), 6: ("I16", 2)}
# CNTK PrimitiveOpType.h (MIT): the id is the position; the enum is append-only.
_OPS = """
    Negate Sigmoid Tanh ReLU Exp Log Sqrt Floor Abs Reciprocal Softmax Hardmax TransposeAxes Where Slice Dropout
    Reshape Pooling SumAll Plus Minus ElementTimes Equal NotEqual Less LessEqual Greater GreaterEqual PackedIndex
    GatherPacked ScatterPacked Times TransposeTimes Convolution SquaredError CrossEntropyWithSoftmax
    ClassificationError PastValue FutureValue ReduceElements BatchNormalization Clip Select Splice Combine
    RandomSample RandomSampleInclusionFrequency ROIPooling Logistic OptimizedRNNStack ReconcileDynamicAxis
    LogSoftmax LogPlus CosDistance Sin Cos Pass Block Unpooling LambdaRank NDCG EditDistanceError NoOp
    LabelsToGraph StopGradient ELU ForwardBackward CosDistanceWithNegativeSamples OneHot Pow ToSequence
    ToSequenceLike UnpackSequence Assign Gather StableSigmoid RandomDistribution Sinh Cosh UnpackBatch ToBatch
    Asin Acos Pad Crop Atanh Asinh TopK Squeeze ConstantOp LatticeSequenceWithSoftmax Cast EyeLikeOp CustomProxyOp
    StraightThrough Tan Atan ConvolutionSequenceShape
""".split()
_KINDS = {0: "input", 1: "output", 2: "parameter", 3: "constant", 4: "placeholder"}
_V1_STRING = re.compile(rb"(?:[\x20-\x7e]\x00){1,512}\x00\x00")
_V1_PRECISION = ("float", "double", "half")
MAX_DEPTH = 24


def _un(value: Any) -> Any:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def _value(node: Any, depth: int = 0) -> Any:
    """A ``DictionaryValue`` as plain data; an ``NDArrayView`` stays a message."""
    message = _un(node)
    if not isinstance(message, dict) or depth > MAX_DEPTH:
        return None
    for key in ("bool_value", "int_value", "size_t_value", "float_value", "double_value", "string_value"):
        if key in message:
            return _un(message[key])
    if "nd_shape_value" in message:
        return _shape(message["nd_shape_value"])
    if "vector_value" in message:
        return [_value(item, depth + 1) for item in _un(message["vector_value"]).get("value", [])]
    if "dictionary_value" in message:
        return _Dictionary(message["dictionary_value"], depth + 1)
    if "nd_array_view_value" in message:
        return dict(ndarray=_un(message["nd_array_view_value"]), node=message["nd_array_view_value"])
    if "axis_value" in message:
        return {key: _un(child) for key, child in _un(message["axis_value"]).items()}
    # proto3 leaves out a zero value of the oneof
    return {1: False, 2: 0, 3: 0, 4: 0.0, 5: 0.0, 6: ""}.get(message.get("value_type"))


def _shape(node: Any) -> list:
    dims: list = []
    for item in (_un(node) or {}).get("shape_dim", []):
        item = _un(item)
        dims.extend(int(_un(d)) for d in (item if isinstance(item, (list, tuple)) else [item]))
    return dims


class _Dictionary(dict):
    """A ``Dictionary`` with its values converted on access."""

    def __init__(self, node: Any, depth: int = 0) -> None:
        entries = (_un(node) or {}).get("data", [])
        super().__init__((_un(e).get("key", ""), e) for e in entries)
        self.depth = depth

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self:
            return default
        return _value(_un(self[key]).get("value"), self.depth)


def _op(code: Any) -> str:
    return _OPS[code] if isinstance(code, int) and 0 <= code < len(_OPS) else f"op{code}"


class Cntk(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.cntk"
    RESULT_KEY = "cntk"
    DEFAULT_NAME = "model.cntk"

    def _root(self) -> Dict[str, Any]:
        return self.root_node().value

    def metadata(self) -> Dict[str, Any]:
        root = self._root()
        if root.get("format") == "v1":
            return dict(format="v1", version=root.get("version"), nodes=root.get("node_count"),
                        **root.get("groups", {}))
        document = _Dictionary(root.get("model"))
        return dict(format="v2", version=document.get("version"), type=document.get("type"),
                    name=document.get("name"), uid=document.get("uid"), root=document.get("root"))

    def regions(self) -> List[Dict[str, Any]]:
        root = self._root()
        found = [dict(region) for region in root.get("regions", [])]
        window = SourceWindow(self._extraction)
        for region in found:
            if region["length"] is None:
                region["length"] = window.remaining(window.start + region["offset"])
        if "node_list_end" in root:
            found.append(dict(kind="opaque", name="node records", offset=root["node_list"],
                              length=root["node_list_end"] - root["node_list"],
                              evidence="per-op payloads are not decoded; matrix records inside are tensors"))
        return found

    # -- v2 -------------------------------------------------------------------------------------------------

    def _variable(self, variable: Any, tensors: dict) -> Optional[str]:
        """The uid of a variable dictionary; its value, if any, is recorded as a tensor."""
        if not isinstance(variable, _Dictionary):
            return None
        uid = variable.get("uid")
        value = variable.get("value")
        if uid and uid not in tensors and isinstance(value, dict) and "ndarray" in value:
            tensors[uid] = self._tensor(value, uid, variable)
        return uid

    def _tensor(self, value: dict, uid: str, variable: _Dictionary) -> Dict[str, Any]:
        view = value["ndarray"]
        code = view.get("data_type", 0)
        name, size = _DTYPES.get(code, (None, 0))
        shape = _shape(view.get("shape"))
        record = dict(name=uid, label=variable.get("name") or "", kind=_KINDS.get(variable.get("kind", 0)),
                      type=name, shape=shape, order="F", offset=None, nbytes=None, data=None)
        if view.get("storage_format", 0):
            record["error"] = "sparse storage is not decoded"
            return record
        for key in ("float_values", "double_values", "bytes_value"):
            if key in view:
                blob = _un(view[key]).get("value")
                if isinstance(blob, pparse.Node):
                    record["offset"] = blob.tell() - SourceWindow(self._extraction).start
                    record["data"] = blob.value
                else:
                    record["data"] = blob
                if record["data"] is not None:
                    record["nbytes"] = len(record["data"])
                    count = 1
                    for dim in shape[:64]:
                        count *= dim
                    if size and count * size != record["nbytes"]:
                        record["size_mismatch"] = count * size
        if "sint32_values" in view:
            record["error"] = "integer values are stored as varints"
        return record

    def _v2(self) -> tuple:
        nodes: List[dict] = []
        tensors: Dict[str, dict] = {}
        inputs: List[str] = []
        done = set()

        def walk(document: _Dictionary, depth: int) -> None:
            for item in document.get("inputs", []) or []:
                uid = self._variable(item, tensors)
                if uid and item.get("kind", 0) == 0:
                    inputs.append(uid)
            for function in document.get("primitive_functions", []) or []:
                if not isinstance(function, _Dictionary):
                    continue
                uid = function.get("uid")
                if uid in done:
                    continue
                done.add(uid)
                block = function.get("block_function_composite")
                attributes = function.get("attributes")
                consumed = []
                for item in function.get("inputs", []) or []:
                    name = item if isinstance(item, str) else self._variable(item, tensors)
                    consumed.append(name)
                nodes.append(dict(
                    index=len(nodes), name=function.get("name") or uid, uid=uid, op_type=_op(function.get("op")),
                    op_id=function.get("op"),
                    op_name=function.get("block_function_op_name"), inputs=consumed,
                    attributes={key: attributes.get(key) for key in attributes} if attributes else {},
                    block=depth,
                ))
                if isinstance(block, _Dictionary) and depth < 8:
                    walk(block, depth + 1)

        root = self._root().get("model")
        if root is not None:
            walk(_Dictionary(root), 0)
        return nodes, tensors, inputs

    # -- v1 -------------------------------------------------------------------------------------------------

    def _v1_operators(self) -> List[tuple]:
        """``(offset, op, name)`` per node record: an op name followed by a name the relation list knows."""
        root = self._root()
        start, end = root.get("node_list"), root.get("node_list_end")
        if end is None:
            return []
        window = SourceWindow(self._extraction)
        names = {name for name, _ in root.get("relations", [])}
        skips = sorted((m["offset"], m["offset"] + m["nbytes"]) for m in root.get("matrices", []))
        found, at, previous = [], start, []
        for low, high in [*skips, (end, end)]:
            data = window.read(window.start + at, max(0, low - at))
            for match in _V1_STRING.finditer(data):
                text = match.group()[:-2].decode("utf-16-le")
                if text in names and previous and previous[-1].isalnum() and previous[-1] not in _V1_PRECISION:
                    found.append((at + match.start(), previous[-1], text))
                    names.discard(text)
                previous = [text]
            at = high
        return found

    # -- shared ---------------------------------------------------------------------------------------------

    def tensors(self) -> List[Dict[str, Any]]:
        root = self._root()
        if root.get("format") != "v1":
            return list(self._v2()[1].values())
        operators = self._v1_operators()
        window = SourceWindow(self._extraction)
        records = []
        for matrix in root.get("matrices", []):
            owner = None
            for offset, _, name in operators:
                if offset >= matrix["offset"]:
                    break
                owner = name
            data = window.read(window.start + matrix["offset"], matrix["nbytes"])
            records.append(dict(
                name=owner or matrix["name"], type={2: "F16", 4: "F32", 8: "F64"}[matrix["elem_size"]],
                shape=[matrix["rows"], matrix["cols"]], order="F", offset=matrix["offset"], nbytes=matrix["nbytes"],
                data=data if len(data) == matrix["nbytes"] else None,
            ))
        return records

    def graph(self) -> Dict[str, Any]:
        """v1 ids are node names; v2 ids are variable uids (``<function uid>_Output_<n>`` for results)."""
        root = self._root()
        edges: List[dict] = []
        errors: List[str] = []
        if root.get("format") == "v1":
            types = {name: op for _, op, name in self._v1_operators()}
            index = {name: i for i, (name, _) in enumerate(root.get("relations", []))}
            nodes = []
            for name, children in root.get("relations", []):
                nodes.append(dict(index=index[name], name=name, op_type=types.get(name), inputs=children,
                                  attributes={}))
                for child in children:
                    if child in index:
                        edges.append(dict(producer=index[child], tensor=child, consumer=index[name]))
                    else:
                        errors.append(f"{name}: unknown input {child}")
            groups = root.get("groups", {})
            return dict(nodes=nodes, edges=edges, inputs=groups.get("Feature", []), outputs=groups.get("Output", []),
                        errors=errors)
        nodes, tensors, inputs = self._v2()
        index = {node["uid"]: node["index"] for node in nodes}
        consumed = set()
        for node in nodes:
            for name in node["inputs"]:
                producer = name.rsplit("_Output_", 1)[0] if isinstance(name, str) and "_Output_" in name else None
                if producer in index:
                    edges.append(dict(producer=index[producer], tensor=name, consumer=node["index"]))
                    consumed.add(producer)
                elif name not in tensors and name not in inputs and not (name or "").startswith("Placeholder"):
                    errors.append(f"{node['uid']}: unresolved input {name}")
        outputs = [f"{n['uid']}_Output_0" for n in nodes if n["uid"] not in consumed and n["block"] == 0]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
