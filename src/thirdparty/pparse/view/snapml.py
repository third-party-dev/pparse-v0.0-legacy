"""SnapML ``.dnn`` (Snap Lens Studio): layers, FP16 weights, name-edge graph, regions (docs/formats/FORMAT-snapml.md).

The file is one protobuf ``dnn.Model`` read with the hand-written ``proto/snapml.pb``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import SNAPML_OPTIONS
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

MAX_RANK_PRODUCT = 1 << 40
LAYER_ATTRS = (
    "filters", "groups", "axis", "operation", "slope", "intercept", "scale", "stride_w", "stride_h", "kernel_w", "kernel_h",
    "pad_1", "pad_2", "pad_3", "pad_4", "pad_5", "is_quantized",
    "field_7", "field_8", "field_10", "field_11", "field_77", "field_85", "field_90", "field_115", "field_116",
)  # fmt: skip


def _un(value: Any) -> Any:
    try:
        while isinstance(value, pparse.Node):
            value = value.value
    except pparse.EndOfDataException:
        return None
    return value


def _msg(value: Any) -> Dict[str, Any]:
    value = _un(value)
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> List[Any]:
    """A repeated field as one flat list (packed runs arrive as a list in the list)."""
    out: List[Any] = []
    for item in _un(value) or []:
        item = _un(item)
        out.extend(item) if isinstance(item, (list, tuple)) else out.append(item)
    return out


def _text(value: Any) -> Any:
    value = _un(value)
    return bytes(value).decode("utf-8", "replace") if isinstance(value, (bytes, bytearray, memoryview)) else value


class SnapTensor(pparse.Tensor):
    def __init__(self, record: Dict[str, Any], window: SourceWindow) -> None:
        self.name: str = record["name"]
        self.record = record
        self._window = window

    def get_type(self) -> str:
        return "F16"

    def get_shape(self) -> List[int]:
        return list(self.record["shape"])

    def get_offsets(self) -> List[int]:
        return [self.record["offset"], self.record["offset"] + self.record["nbytes"]]

    def get_data_bytes(self) -> bytes:
        return self._window.read(self._window.start + self.record["offset"], self.record["nbytes"])

    def as_numpy(self) -> Any:
        if self.record["problem"]:
            raise pparse.UnsupportedFormatException(f"{self.name}: {self.record['problem']}")
        count = self.record["elem_count"]
        return numpy.frombuffer(self.get_data_bytes()[: 2 * count], dtype="<f2").reshape(self.record["shape"])


class SnapML(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.dnn"
    PARSER_OPTIONS = SNAPML_OPTIONS

    def model(self) -> Dict[str, Any]:
        return _msg(self.root_node())

    def _nodes(self) -> List[Dict[str, Any]]:
        return [_msg(node) for node in _un(self.model().get("node")) or []]

    def metadata(self) -> Dict[str, Any]:
        model = self.model()
        return {"format": "snapml", "name": _text(model.get("name")), "version": _un(model.get("version")),
                "field_14": _un(model.get("field_14"))}  # fmt: skip

    def inputs(self) -> List[Dict[str, Any]]:
        return self._parameters("input") or self._legacy_inputs()

    def outputs(self) -> List[Dict[str, Any]]:
        return self._parameters("output")

    def _parameters(self, key: str) -> List[Dict[str, Any]]:
        out = []
        for item in _un(self.model().get(key)) or []:
            item = _msg(item)
            shape = _msg(item.get("shape"))
            out.append({"name": _text(item.get("name")), "shape": [_un(shape.get(f"dim{i}")) or 0 for i in range(4)]})
        return out

    def _legacy_inputs(self) -> List[Dict[str, Any]]:
        """``input_name`` with four ``input_shape`` values each (stored order kept as is)."""
        names = [_text(n) for n in _list(self.model().get("input_name"))]
        dims = _list(self.model().get("input_shape"))
        return [{"name": name, "shape": dims[4 * i : 4 * i + 4]} for i, name in enumerate(names)]

    def layers(self) -> List[Dict[str, Any]]:
        out = []
        for index, node in enumerate(self._nodes()):
            layer = _msg(node.get("layer"))
            out.append(
                {
                    "index": index,
                    "name": _text(layer.get("name")),
                    "op_type": _text(layer.get("type")),
                    "inputs": [_text(n) for n in _list(node.get("input"))],
                    "outputs": [_text(n) for n in _list(node.get("output"))],
                    "attributes": {key: _un(layer[key]) for key in LAYER_ATTRS if key in layer},
                    "weights": len(_un(layer.get("weight")) or []),
                }
            )
        return out

    def records(self) -> List[Dict[str, Any]]:
        if hasattr(self, "_records"):
            return self._records
        window = SourceWindow(self._extraction)
        out = []
        for node in self._nodes():
            layer = _msg(node.get("layer"))
            lname = _text(layer.get("name"))
            for number, item in enumerate(_un(layer.get("weight")) or []):
                tensor = _msg(item)
                shape = [_un(tensor.get(f"dim{i}")) or 0 for i in range(4)]
                count = 1
                for dim in shape:
                    count = min(count * max(dim, 0), MAX_RANK_PRODUCT)
                record: Dict[str, Any] = dict(name=f"{lname}.weight{number}", layer=lname, index=number, type="F16",
                                              shape=shape, elem_count=count, offset=None, nbytes=0, problem=None)  # fmt: skip
                blob = tensor.get("data")
                if "quantized_data" in tensor and blob is None:
                    record["problem"] = "quantized_data only (layout unknown)"
                if isinstance(blob, pparse.Node):
                    record["offset"] = blob.tell() - window.start
                    record["nbytes"] = len(_un(blob) or b"")
                    expected = 2 * count + (2 * count) % 4
                    if record["nbytes"] != expected:
                        record["problem"] = f"{record['nbytes']} bytes, FP16 x {count} padded to 4 is {expected}"
                elif blob is None and record["problem"] is None:
                    record["problem"] = "no data"
                out.append(record)
        self._records = out
        return out

    def tensor_names(self) -> List[str]:
        return [r["name"] for r in self.records()]

    def tensor(self, name: str) -> SnapTensor:
        for record in self.records():
            if record["name"] == name:
                return SnapTensor(record, SourceWindow(self._extraction))
        raise KeyError(name)

    def tensors(self) -> List[SnapTensor]:
        window = SourceWindow(self._extraction)
        return [SnapTensor(r, window) for r in self.records()]

    def graph(self) -> Dict[str, Any]:
        """Layers as nodes, edges by tensor name (names may repeat: every writer is listed)."""
        layers = self.layers()
        producers: Dict[str, List[int]] = {}
        consumers: Dict[str, List[int]] = {}
        for layer in layers:
            for name in layer["outputs"]:
                producers.setdefault(name, []).append(layer["index"])
            for name in layer["inputs"]:
                consumers.setdefault(name, []).append(layer["index"])
        inputs = {p["name"] for p in self.inputs()}
        outputs = self.outputs()
        unresolved = sorted(n for n in consumers if n not in producers and n not in inputs)
        missing_outputs = [o["name"] for o in outputs if o["name"] not in producers]
        return {
            "kind": "snapml",
            "nodes": layers,
            "edges": [{"tensor": n, "producers": producers.get(n, []), "consumers": consumers.get(n, [])}
                      for n in sorted(set(producers) | set(consumers))],  # fmt: skip
            "inputs": self.inputs(),
            "outputs": outputs,
            "initializers": self.tensor_names(),
            "unresolved": unresolved,
            "missing_outputs": missing_outputs,
        }

    def problems(self) -> List[str]:
        graph = self.graph()
        out = [f"{r['name']}: {r['problem']}" for r in self.records() if r["problem"]]
        out += [f"consumed name {n!r} has no producer" for n in graph["unresolved"]]
        out += [f"graph output {n!r} has no producer" for n in graph["missing_outputs"]]
        return out

    def size(self) -> Optional[int]:
        window = SourceWindow(self._extraction)
        end = window.end()
        return None if end is None else end - window.start

    def regions(self) -> List[Dict[str, Any]]:
        """FP16 payloads are ``data``; everything else is protobuf structure (the parse tiles the file)."""
        size = self.size() or 0
        out: List[Dict[str, Any]] = []
        at = 0
        for record in sorted((r for r in self.records() if r["offset"] is not None), key=lambda r: r["offset"]):
            if record["offset"] > at:
                out.append(dict(kind="structure", name="dnn.Model", offset=at, length=record["offset"] - at, evidence="protobuf fields"))
            out.append(dict(kind="data", name=record["name"], offset=record["offset"], length=record["nbytes"], evidence="Tensor.data (FP16)"))
            at = record["offset"] + record["nbytes"]
        if size > at:
            out.append(dict(kind="structure", name="dnn.Model", offset=at, length=size - at, evidence="protobuf fields"))
        return out

    def coverage(self) -> Dict[str, Any]:
        from thirdparty.pparse.view.fbs import coverage

        return coverage(self.regions())
