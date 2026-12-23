"""SNPE / QAIRT DLC: graphs (v3 and v4 schemas), parameters and the converter provenance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import get, items, unwrap

# QNN ``Qnn_DataType_t`` (v4) -> (dtype, bits)
_QNN = {
    0x0008: ("I8", 8), 0x0016: ("I16", 16), 0x0032: ("I32", 32), 0x0064: ("I64", 64), 0x0108: ("U8", 8),
    0x0116: ("U16", 16), 0x0132: ("U32", 32), 0x0164: ("U64", 64), 0x0216: ("F16", 16), 0x0226: ("BF16", 16),
    0x0232: ("F32", 32), 0x0264: ("F64", 64), 0x0304: ("I4", 4), 0x0308: ("I8", 8), 0x0316: ("I16", 16),
    0x0332: ("I32", 32), 0x0404: ("U4", 4), 0x0408: ("U8", 8), 0x0416: ("U16", 16), 0x0432: ("U32", 32),
    0x0508: ("BOOL", 8),
}
_V3 = {6: ("U8", 8), 9: ("F32", 32)}
STATIC = 4  # QNN_TENSOR_TYPE_STATIC: the tensor has data in model.params
MAX_METADATA = 4 << 20
MAX_DEPTH = 32


def _strings(table: Any, key: str) -> list:
    return [unwrap(item) for item in get(table, key, [])]


def _vector(table: Any, key: str, source: Any) -> Optional[Dict[str, Any]]:
    """A byte vector as ``{offset, nbytes, node}`` within the member (``source``), without reading it."""
    raw = unwrap_table(table).get(key)
    if not isinstance(raw, pparse.Node):
        return None
    position = raw.tell() + 4  # a vector node sits at its length prefix, loaded or deferred
    own = raw.ctx().parser().source()
    window = SourceWindow(own)
    nbytes = int.from_bytes(window.read(position - 4, 4), "little")
    return dict(offset=position - SourceWindow(source).start, nbytes=nbytes, source=own, position=position)


def unwrap_table(table: Any) -> dict:
    value = unwrap(table)
    return value if isinstance(value, dict) else {}


class Dlc(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.dlc"
    RESULT_KEY = "dlc"
    DEFAULT_NAME = "unnamed.dlc"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def _part(self, name: str) -> Optional[Dict[str, Any]]:
        value = self._value()
        if value.get("kind") == "archive":
            part = value.get("parts", {}).get(name)
            return part.value if part is not None else None
        wanted = ("NETD",) if name == "model" else ("NETP", "NR64")
        return value if value.get("identifier") in wanted else None

    def _tables(self, name: str) -> Optional[dict]:
        part = self._part(name)
        return get(part["tables"], "root_table") if part and part.get("tables") is not None else None

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        found: Dict[str, Any] = {"container": value.get("kind")}
        for name in ("model", "model.params"):
            part = self._part(name)
            if part:
                found[name] = {key: part[key] for key in ("identifier", "major", "minor")}
        member = value.get("members", {}).get("dlc.metadata")
        if member and member["child"] is not None:
            child = value["zip"].ctx().parser().source().children()[member["child"]]
            window = SourceWindow(child)
            text = window.read(window.start, MAX_METADATA).decode("utf-8", "replace")
            found["info"] = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        return found

    def regions(self) -> List[Dict[str, Any]]:
        found = [dict(region) for region in self._value().get("regions", [])]
        for name in ("model", "model.params"):
            part = self._part(name)
            if part and part is not self._value():
                found += [dict(region, name=f"{name}: {region['name']}") for region in part.get("regions", [])]
        return found

    def _version(self) -> int:
        part = self._part("model") or self._part("model.params") or {}
        return part.get("major", 0)

    # ----- parameters -----
    def _parameters(self) -> Dict[tuple, Dict[str, Any]]:
        """``(graph, node or None, tensor name)`` -> where the bytes are."""
        part, table = self._part("model.params"), self._tables("model.params")
        if table is None:
            return {}
        found: Dict[tuple, Dict[str, Any]] = {}
        source = self._source("model.params")
        if part["major"] == 3:
            for node in items(table, "nodes"):
                for weight in items(node, "weights"):
                    data = get(weight, "data", {})
                    entry = dict(dtype=get(data, "dtype"), shape=_strings(weight, "shape"))
                    where = _vector(data, "bytes", source)
                    if where is None and data.get("floats") is not None:
                        offset = data["floats"].tell() + 4 - SourceWindow(source).start
                        floats = _strings(data, "floats")
                        entry.update(values=floats, offset=offset, nbytes=4 * len(floats))
                    else:
                        entry.update(where or {})
                    found[get(node, "name"), get(weight, "name")] = entry
            return found
        buffers = None
        if part["identifier"] == "NR64":
            buffers = iter(items(table, "buffers"))
            nested = part.get("params")
            table = get(nested, "root_table") if nested is not None else {}

        def place(tensor: Any) -> Dict[str, Any]:
            if buffers is not None:
                return _vector(next(buffers, {}), "bytes", source) or {}
            return _vector(tensor, "bytes", source) or {}

        graphs = items(table, "graphs")
        # NR64: buffers are consumed in the order the nested NETP lists names: graph tensors, then node tensors.
        for graph in graphs:
            name = get(graph, "name")
            for tensor in items(graph, "tensors"):
                found[name, None, get(tensor, "name")] = place(tensor)
            for number, node in enumerate(items(graph, "nodes")):
                for tensor in items(node, "tensors"):
                    found[name, number, get(tensor, "name")] = place(tensor)
        return found

    def _source(self, name: str) -> Any:
        value = self._value()
        if value.get("kind") == "archive":
            return value["parts"][name].ctx().parser().source()
        return self._extraction

    def _fill(self, record: Dict[str, Any], where: Optional[Dict[str, Any]], bits: Optional[int]) -> Dict[str, Any]:
        record.update(member=None, offset=None, nbytes=None, data=None)
        if not where:
            return record
        count = 1
        for dim in record["shape"]:
            count *= max(dim, 0)
        record.update(member="model.params", offset=where.get("offset"), nbytes=where.get("nbytes"))
        if bits and where.get("nbytes") is not None and where["nbytes"] != (count * bits + 7) // 8:
            record["size_mismatch"] = (count * bits + 7) // 8
        if "values" in where:
            record["data"] = where["values"]
        elif "position" in where:
            record["data"] = SourceWindow(where["source"]).read(where["position"], where["nbytes"])
        return record

    def tensors(self) -> List[Dict[str, Any]]:
        """Tensors that carry data. ``offset`` is relative to the ``model.params`` member."""
        parameters = self._parameters()
        model = self._tables("model")
        records = []
        if self._version() == 3:
            for (node, name), where in parameters.items():
                dtype, bits = _V3.get(where.get("dtype"), (None, None))
                record = dict(name=f"{node}/{name}", type=dtype, shape=where.get("shape", []))
                records.append(self._fill(record, where, bits))
            return records
        for graph in items(model, "graphs"):
            graph_name = get(graph, "name")
            found = [(None, tensor) for tensor in items(graph, "tensors") if get(tensor, "location", 0) == STATIC]
            for number, node in enumerate(items(graph, "nodes")):
                found += [(number, get(a, "tensor")) for a in items(node, "attributes") if a.get("tensor") is not None]
            for number, tensor in found:
                code = get(tensor, "dtype", 0)
                dtype, bits = _QNN.get(code, (None, None))
                record = dict(
                    graph=graph_name, name=get(tensor, "name"), type=dtype, type_id=code, shape=_strings(tensor, "shape")
                )
                records.append(self._fill(record, parameters.get((graph_name, number, record["name"])), bits))
        return records

    # ----- graph -----
    def _attribute3(self, attribute: Any, depth: int = 0) -> Any:
        kind = get(attribute, "type", 0)
        scalar = {1: ("bool_value", False), 2: ("int32_value", 0), 3: ("uint32_value", 0), 4: ("float32_value", 0.0),
                  5: ("string_value", "")}.get(kind)
        if scalar:
            return get(attribute, *scalar)
        vector = {7: "byte_list", 8: "int32_list", 9: "float32_list"}.get(kind)
        if vector:
            return list(_strings(attribute, vector)) if vector != "byte_list" else list(get(attribute, vector, b""))
        if kind == 11 and depth < MAX_DEPTH:
            return {get(a, "name"): self._attribute3(a, depth + 1) for a in items(attribute, "attributes")}
        return None

    def _attribute4(self, attribute: Any) -> Any:
        if get(attribute, "kind", 0) == 1:
            return dict(tensor=get(get(attribute, "tensor"), "name"))
        value = get(attribute, "value", {})
        kind = get(value, "kind", 0)
        if kind in (0x0608, 0x7FFFFFFF):
            return get(value, "string_value", "")
        if kind == 0x0232:
            return get(value, "float32_value", 0.0)
        number = get(value, "int32_value", 0)
        return bool(number) if kind == 0x0508 else number

    def graph(self) -> Dict[str, Any]:
        model = self._tables("model")
        if model is None:
            return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[])
        three = self._version() == 3
        graphs = [model] if three else items(model, "graphs")
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        for number, graph in enumerate(graphs):
            producer: Dict[str, int] = {}
            first = len(nodes)
            for node in items(graph, "nodes"):
                index = len(nodes)
                produced = _strings(node, "outputs")
                for name in produced:
                    producer[name] = index
                attributes = {
                    get(a, "name"): self._attribute3(a) if three else self._attribute4(a)
                    for a in items(node, "attributes")
                }
                nodes.append(
                    dict(
                        index=index, graph=number, name=get(node, "name"), op_type=get(node, "type"),
                        inputs=_strings(node, "inputs"), outputs=produced, attributes=attributes,
                    )
                )
                if nodes[-1]["op_type"] == "Input":
                    inputs += produced
            consumed = set()
            for node in nodes[first:]:
                for name in node["inputs"]:
                    consumed.add(name)
                    if name in producer and producer[name] != node["index"]:
                        edges.append(dict(producer=producer[name], tensor=name, consumer=node["index"]))
            if not three:
                declared = {get(t, "name"): get(t, "location", 0) for t in items(graph, "tensors")}
                errors += [f"tensor {name} is not declared" for name in sorted(consumed - set(declared) - set(producer))]
                inputs += [name for name in consumed if name not in producer and declared.get(name) != STATIC]
            outputs += [name for node in nodes[first:] for name in node["outputs"] if name not in consumed]
        return dict(nodes=nodes, edges=edges, inputs=list(dict.fromkeys(inputs)), outputs=outputs, errors=errors)
