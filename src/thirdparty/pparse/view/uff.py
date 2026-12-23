"""UFF: weights, operators and graph from the binary or text ``uff.MetaGraph``."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

# DataType -> (dtype name, bytes); the text form writes the enum name.
_DTYPES = {
    "DT_INT8": ("I8", 1), "DT_INT16": ("I16", 2), "DT_INT32": ("I32", 4), "DT_INT64": ("I64", 8),
    "DT_FLOAT16": ("F16", 2), "DT_FLOAT32": ("F32", 4),
}
_CODES = {65544: "DT_INT8", 65552: "DT_INT16", 65568: "DT_INT32", 65600: "DT_INT64", 131088: "DT_FLOAT16",
          131104: "DT_FLOAT32"}
MAX_DEPTH = 16


def _un(value: Any) -> Any:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def _flat(value: Any) -> list:
    """Repeated values; packed runs arrive as nested lists."""
    found: list = []
    for item in value if isinstance(value, (list, tuple)) else [value]:
        item = item if isinstance(item, pparse.Node) and isinstance(item.value, dict) else _un(item)
        found.extend(_flat(item) if isinstance(item, (list, tuple)) else [item])
    return found


class _Message:
    """One message of either tree: ``values(name)`` lists a field's occurrences."""

    def __init__(self, node: Any) -> None:
        self.node = node
        value = _un(node)
        self.fields: Dict[str, list] = {}
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(key, str):
                    # A blob stays a node, so that its file offset is still known.
                    self.fields[key] = [child] if key == "blob" else _flat(child)
        elif isinstance(value, list):
            for record in value:
                if isinstance(record, dict) and "name" in record:
                    found = [record["value"]] if record["name"] == "blob" else _flat_text(record)
                    self.fields.setdefault(record["name"], []).extend(found)

    def get(self, name: str, default: Any = None) -> Any:
        found = self.fields.get(name)
        return _un(found[0]) if found else default

    def message(self, name: str) -> Optional["_Message"]:
        found = self.fields.get(name)
        return _Message(found[0]) if found else None

    def messages(self, name: str) -> Iterator["_Message"]:
        return (_Message(item) for item in self.fields.get(name, []))

    def map(self, name: str) -> Dict[str, "_Message"]:
        return {entry.get("key", ""): entry.message("value") or _Message(None) for entry in self.messages(name)}


def _flat_text(record: dict) -> list:
    """The value(s) of one text-format field, typed like the binary form."""
    value = record["value"]
    if isinstance(value, pparse.Node):
        items = value.value
        if record.get("kind") == "list":
            return [found for item in items for found in _flat_text(item)]
        return [value]
    return [_scalar(record.get("kind"), value)]


def _scalar(kind: Any, value: Any) -> Any:
    """The text parser keeps scalars as spelled: strings as bytes, everything else as text."""
    if kind == "string" and isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    try:
        if kind == "integer":
            return int(value, 0)
        if kind == "float":
            return float(value.rstrip("fF"))
    except ValueError:
        return value
    return {"true": True, "false": False}.get(value, value) if kind == "identifier" else value


def _data(data: _Message, depth: int = 0) -> Any:
    """A ``Data`` value as plain Python."""
    for key in ("s", "d", "b", "i", "ref", "dtype"):
        if key in data.fields:
            value = data.get(key)
            return _CODES.get(value, value) if key == "dtype" else value
    for key in ("s_list", "d_list", "b_list", "i_list", "dtype_list"):
        if key in data.fields:
            items = data.message(key).fields.get("val", [])
            return [_CODES.get(v, v) if key == "dtype_list" else _un(v) for v in items]
    for key in ("blob", "dim_orders", "dim_orders_list"):
        if key in data.fields:
            return f"<{key}>"
    return None


class Uff(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.uff"
    RESULT_KEY = "uff"
    DEFAULT_NAME = "model.uff"

    def _model(self) -> _Message:
        return _Message(self.root_node().value.get("model"))

    def metadata(self) -> Dict[str, Any]:
        model = self._model()
        return dict(
            format=self.root_node().value.get("format"), version=model.get("version"),
            descriptor_core_version=model.get("descriptor_core_version"),
            descriptors={d.get("id"): d.get("version") for d in model.messages("descriptors")},
            graphs=[g.get("id") for g in model.messages("graphs")],
        )

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value.get("regions", [])]

    def _nodes(self) -> Iterator[tuple]:
        for graph in self._model().messages("graphs"):
            for node in graph.messages("nodes"):
                yield graph.get("id"), node, node.map("fields")

    def tensors(self) -> List[Dict[str, Any]]:
        """One record per ``Const`` node. ``offset`` is in the file (binary only)."""
        referenced = self._model().map("referenced_data")
        start = SourceWindow(self._extraction).start
        found = []
        for graph, node, fields in self._nodes():
            if node.get("operation") != "Const":
                continue
            dtype = _data(fields["dtype"]) if "dtype" in fields else None
            name, size = _DTYPES.get(dtype, (None, 0))
            shape = _data(fields["shape"]) if "shape" in fields else []
            record = dict(name=node.get("id"), graph=graph, type=name, shape=shape or [], ref=None, offset=None,
                          nbytes=None, data=None)
            values = fields.get("values")
            if values is not None and "ref" in values.fields:
                record["ref"] = values.get("ref")
                values = referenced.get(record["ref"])
                if values is None:
                    record["error"] = "the referenced data is not in the file"
            blob = values.fields.get("blob", [None])[0] if values is not None else None
            if isinstance(blob, pparse.Node):
                record["offset"] = blob.tell() - start
                blob = blob.value
            if isinstance(blob, bytes) and blob.startswith(b"(...") and b"skipped" in blob[:80]:
                record["error"] = blob[:80].decode("ascii", "replace")  # a text dump with the bytes left out
            elif blob is not None:
                record.update(data=blob, nbytes=len(blob))
                count = 1
                for dim in record["shape"][:64]:
                    count *= dim
                if size and count * size != len(blob):
                    record["size_mismatch"] = count * size
            found.append(record)
        return found

    def graph(self) -> Dict[str, Any]:
        """A node's id is also the name of its single output."""
        nodes: List[dict] = []
        edges: List[dict] = []
        errors: List[str] = []
        index: Dict[tuple, int] = {}
        inputs, outputs = [], []
        for graph, node, fields in self._nodes():
            record = dict(
                index=len(nodes), name=node.get("id"), op_type=node.get("operation"), graph=graph,
                inputs=[_un(i) for i in node.fields.get("inputs", [])],
                attributes={key: _data(value) for key, value in fields.items()},
            )
            index[(graph, record["name"])] = record["index"]
            nodes.append(record)
        for record in nodes:
            for name in record["inputs"]:
                producer = index.get((record["graph"], name))
                if producer is None:
                    errors.append(f"{record['name']}: unknown input {name}")
                else:
                    edges.append(dict(producer=producer, tensor=name, consumer=record["index"]))
            if record["op_type"] == "Input":
                inputs.append(record["name"])
            if record["op_type"] == "MarkOutput":
                outputs.extend(record["inputs"])
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
