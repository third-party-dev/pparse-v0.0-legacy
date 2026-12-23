"""ESP-DL ``.espdl`` models and packages: an ONNX-shaped graph with power-of-two quantization."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import get, items, unwrap

# espdl.TensorDataType
_DTYPES = {
    1: ("F32", 4), 2: ("U8", 1), 3: ("I8", 1), 4: ("U16", 2), 5: ("I16", 2), 6: ("I32", 4), 7: ("I64", 8),
    9: ("BOOL", 1), 10: ("F16", 2), 11: ("F64", 8), 12: ("U32", 4), 13: ("U64", 8),
}
_TYPED = ("float_data", "int32_data", "int64_data", "double_data", "uint64_data", "string_data")
MAX_DIMS = 16


def _scalars(table: Any, key: str) -> list:
    return [unwrap(item) for item in get(table, key, [])]


def _attribute(table: Any) -> Any:
    """The one value an ``espdl.Attribute`` carries, chosen by its type (scalars are wrapped in tables)."""
    kind = get(table, "attr_type", 0)
    if kind == 1:
        return get(get(table, "f"), "f", 0.0)
    if kind == 2:
        return get(get(table, "i"), "i", 0)
    if kind == 3:
        return bytes(get(table, "s", b"")).decode("utf-8", "replace")
    if kind == 6:
        return _scalars(table, "floats")
    if kind == 7:
        return _scalars(table, "ints")
    if kind == 8:
        return _scalars(table, "strings")
    return None  # tensor, graph and type values stay in the parse tree


class Espdl(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.espdl"
    RESULT_KEY = "espdl"
    DEFAULT_NAME = "unnamed.espdl"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def _graphs(self):
        """``(model number, entry, Model table)`` for every readable model."""
        for number, entry in enumerate(self._value().get("models", [])):
            if entry.get("model") is not None:
                yield number, entry, get(entry["model"], "root_table", {})

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        found = {key: value[key] for key in ("format", "package_version", "package_size", "sha256") if key in value}
        found["models"] = []
        tables = {number: table for number, _entry, table in self._graphs()}
        for number, entry in enumerate(value.get("models", [])):
            record = {key: entry[key] for key in ("name", "format", "offset", "data_length", "encrypted")}
            table = tables.get(number)
            if table is not None:
                for key in ("ir_version", "producer_name", "producer_version", "domain", "model_version", "doc_string"):
                    record[key] = get(table, key)
                record["properties"] = {get(e, "key"): get(e, "value") for e in items(table, "metadata_props")}
            found["models"].append(record)
        return found

    def regions(self) -> List[Dict[str, Any]]:
        window = SourceWindow(self._extraction)
        found = [dict(region) for region in self._value().get("regions", [])]
        for region in found:
            if region["length"] is None:
                region["length"] = window.remaining(window.start + region["offset"])
        return found

    def verify_package(self) -> Optional[bool]:
        """PDL3 SHA-256 over the package with the digest field zeroed; ``None`` when there is none."""
        value = self._value()
        size = value.get("package_size")
        if value.get("format") != "PDL3" or size < 56:
            return None
        window = SourceWindow(self._extraction)
        data = window.read(window.start, size)
        if len(data) != size:
            return None
        return hashlib.sha256(data[:24] + bytes(32) + data[56:]).hexdigest() == value["sha256"]

    def tensors(self) -> List[Dict[str, Any]]:
        """Initializers. ``offset`` is relative to the file; ``exponents`` give scales of ``2**e``."""
        records = []
        for number, entry, table in self._graphs():
            for tensor in items(get(table, "graph"), "initializer"):
                dtype, width = _DTYPES.get(get(tensor, "data_type", 0), (None, None))
                shape = _scalars(tensor, "dims")
                record = dict(
                    model=number, name=get(tensor, "name"), type=dtype, shape=shape,
                    exponents=_scalars(tensor, "exponents"), offset=None, nbytes=None, data=None,
                )
                count = 1
                for dim in shape[:MAX_DIMS]:
                    count *= max(dim, 0)
                if width and len(shape) <= MAX_DIMS:
                    record["nbytes"] = count * width
                raw = tensor.get("raw_data")
                if isinstance(raw, pparse.Node):
                    record.update(self._raw(entry, raw, record["nbytes"]))
                else:
                    typed = next((key for key in _TYPED if tensor.get(key) is not None), None)
                    if typed:
                        record["data"] = _scalars(tensor, typed)
                records.append(record)
        return records

    def _raw(self, entry: dict, raw: pparse.Node, nbytes: Optional[int]) -> Dict[str, Any]:
        """``raw_data`` is padded to 16 bytes: the tensor is its first ``nbytes``."""
        window = SourceWindow(entry["model"].ctx().parser().source())
        position = raw.tell() + 4  # a vector node sits at its length prefix, loaded or deferred
        stored = int.from_bytes(window.read(position - 4, 4), "little") * 16
        base = SourceWindow(self._extraction).start
        record = dict(offset=position - base, stored_bytes=stored)
        if nbytes is None or nbytes > stored:
            record["nbytes"] = None
        else:
            record["data"] = window.read(position, nbytes)
        return record

    def graph(self) -> Dict[str, Any]:
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        for number, _entry, table in self._graphs():
            graph = get(table, "graph")
            constants = {get(t, "name") for t in items(graph, "initializer")}
            declared = [get(v, "name") for v in items(graph, "input")]
            producer: Dict[str, int] = {}
            first = len(nodes)
            for node in items(graph, "node"):
                index = len(nodes)
                produced = _scalars(node, "output")
                for name in produced:
                    producer[name] = index
                nodes.append(
                    dict(
                        index=index, model=number, name=get(node, "name"), op_type=get(node, "op_type"),
                        inputs=_scalars(node, "input"), outputs=produced,
                        attributes={get(a, "name"): _attribute(a) for a in items(node, "attribute")},
                    )
                )
            for node in nodes[first:]:
                for name in node["inputs"]:
                    if name in producer:
                        edges.append(dict(producer=producer[name], tensor=name, consumer=node["index"]))
                    elif name and name not in constants and name not in declared:
                        errors.append(f"tensor {name} of node {node['index']} has no source")
            inputs += [name for name in declared if name not in constants]
            outputs += [get(v, "name") for v in items(graph, "output")]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
