"""MindSpore MindIR (``mind_ir.ModelProto``) over the schema-driven protobuf reader. See FORMAT-mindir.md."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf import MINDIR_OPTIONS
from thirdparty.pparse.lazy.protobuf.state import UNKNOWN_FIELDS
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View

# TensorProto.DataType -> (registry name, bytes per element)
_DTYPES = {
    1: ("F32", 4), 2: ("U8", 1), 3: ("I8", 1), 4: ("U16", 2), 5: ("I16", 2), 6: ("I32", 4), 7: ("I64", 8),
    9: ("BOOL", 1), 10: ("F16", 2), 11: ("F64", 8), 12: ("U32", 4), 13: ("U64", 8), 14: ("C64", 8),
    15: ("C128", 16), 16: ("BF16", 2), 17: ("F64", 8),
}
_TYPED = ("float_data", "int32_data", "int64_data", "double_data", "uint64_data", "string_data")
_INTEGERS = (2, 3, 4, 5, 6, 7, 12, 13)
MAX_DEPTH = 32
MAX_EXTERNAL = 1 << 32


def _value(value: Any) -> Any:
    """A field value; a message or deferred field that the file does not hold reads as ``None``."""
    try:
        while isinstance(value, pparse.Node):
            value = value.value
    except pparse.EndOfDataException:
        return None
    return value


def _msg(value: Any) -> dict:
    value = _value(value)
    return value if isinstance(value, dict) else {}


def _list(message: dict, key: str) -> list:
    found = _value(message.get(key, []))
    if found is None:
        return []
    out: list = []
    for item in found if isinstance(found, (list, tuple)) else [found]:
        item = _value(item)
        out.extend(item) if isinstance(item, (list, tuple)) else out.append(item)
    return out


def _text(value: Any) -> Any:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def _op_type(name: str) -> str:
    """``REF::Conv2D:4`` -> ``Conv2D``."""
    name = name[5:] if name.startswith("REF::") else name
    head, _, tail = name.rpartition(":")
    return head if head and tail.isdigit() else name


class Mindir(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.protobuf"
    RESULT_KEY = "protobuf"
    DEFAULT_NAME = "unnamed.mindir"
    PARSER_OPTIONS = MINDIR_OPTIONS

    def __init__(self, extraction: Any = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._directory: Optional[Path] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> "Mindir":
        self._directory = Path(fpath).parent
        return super().open_fpath(fpath, recursion=recursion)

    def _model(self) -> dict:
        return _msg(self.root_node())

    def _graphs(self):
        model = self._model()
        yield _msg(model.get("graph"))
        for function in _list(model, "functions"):
            yield _msg(function)

    def metadata(self) -> Dict[str, Any]:
        model = self._model()
        keys = (
            "ir_version", "producer_name", "producer_version", "domain", "model_version", "doc_string",
            "little_endian", "mind_ir_version",
        )
        found = {key: _value(model[key]) for key in keys if key in model}
        user = {}
        for entry in _list(model, "user_info"):
            entry = _msg(entry)
            user[_text(_value(entry.get("key")))] = _text(_value(entry.get("value")))
        found["user_info"] = user
        found["graph_name"] = _value(_msg(model.get("graph")).get("name"))
        return found

    # ----- tensors -----
    def _external(self, reference: dict) -> Dict[str, Any]:
        location = _value(reference.get("location")) or ""
        offset, length = _value(reference.get("offset")) or 0, _value(reference.get("length"))
        record: Dict[str, Any] = dict(data_file=location, offset=offset, nbytes=length, data=None, missing=True)
        path = PurePosixPath(location)
        if self._directory is None or path.is_absolute() or ".." in path.parts or not location:
            return record
        companion = self._directory / location
        if companion.is_file() and offset >= 0 and (length is None or 0 <= length <= MAX_EXTERNAL):
            with companion.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(-1 if length is None else length)
            if length is None or len(data) == length:
                record.update(data=data, missing=False)
        return record

    def _tensor(self, tensor: dict, name: Optional[str] = None) -> Dict[str, Any]:
        code = _value(tensor.get("data_type")) or 0
        dtype, width = _DTYPES.get(code, (None, None))
        shape = _list(tensor, "dims")
        record: Dict[str, Any] = dict(
            name=name or _value(tensor.get("name")), ref_key=_value(tensor.get("ref_key")), type=dtype,
            type_id=code, shape=shape, compression=_value(tensor.get("compression_type")) or 0,
            offset=None, nbytes=None, data=None,
        )
        raw = tensor.get("raw_data")
        if isinstance(raw, pparse.Node):
            record.update(offset=raw.tell() - source_window(self._extraction)[1], nbytes=raw.length())
            record["data"] = _value(raw)
        elif tensor.get("external_data") is not None:
            record.update(self._external(_msg(tensor["external_data"])))
        else:
            typed = next((key for key in _TYPED if tensor.get(key) is not None), None)
            if typed:
                record["data"] = _list(tensor, typed)
        count = 1
        for dim in shape[:16]:
            count *= max(dim, 0)
        if width and record["nbytes"] is not None and not record["compression"] and record["nbytes"] != count * width:
            record["size_mismatch"] = count * width
        return record

    def _constants(self, graph: dict):
        """``(value name, TensorProto)`` of the tensor constants of a graph."""
        for node in _list(graph, "node"):
            node = _msg(node)
            if _value(node.get("op_type")) != "Constant":
                continue
            outputs = [_text(v) for v in _list(node, "output")]
            for attribute in _list(node, "attribute"):
                tensor = _msg(attribute).get("t")
                if tensor is not None:
                    yield (outputs[0] if outputs else _value(node.get("name"))), _msg(tensor)

    def tensors(self) -> List[Dict[str, Any]]:
        records = []
        for graph in self._graphs():
            records += [self._tensor(_msg(item)) for item in _list(graph, "parameter")]
            records += [self._tensor(tensor, name) for name, tensor in self._constants(graph)]
        return records

    # ----- graph -----
    def _attribute(self, attribute: dict, depth: int = 0) -> Any:
        # A tuple or list attribute repeats ints/floats/strings; ``type`` then names the element type.
        for key in ("ints", "floats", "doubles", "strings"):
            if attribute.get(key) is not None:
                return [_text(v) for v in _list(attribute, key)]
        kind = _value(attribute.get("type")) or 0
        if kind == 9:
            return bool(_value(attribute.get("i")))
        if kind in _INTEGERS:
            return _value(attribute.get("i")) or 0
        if kind in (1, 10):
            return _value(attribute.get("f")) or 0.0
        if kind == 11:
            return _value(attribute.get("d")) or 0.0
        if kind == 8:
            return _text(_value(attribute.get("s")) or b"")
        if kind in (20, 21, 22) and depth < MAX_DEPTH:
            values = [_msg(item) for item in _list(attribute, "values")]
            decoded = [self._attribute(item, depth + 1) for item in values]
            if kind == 22:
                return {_value(item.get("name")): found for item, found in zip(values, decoded)}
            return decoded
        if kind == 18:
            return dict(graph=_value(_msg(attribute.get("g")).get("name")))
        if kind == 25:
            return None
        for key in ("i", "f", "d", "s"):
            if attribute.get(key) is not None:
                return _text(_value(attribute[key]))
        return None

    def _attributes(self, holder: dict, key: str = "attribute") -> Dict[str, Any]:
        found = {}
        for attribute in _list(holder, key):
            attribute = _msg(attribute)
            if attribute.get("name") is None:
                continue
            found[_value(attribute.get("name"))] = self._attribute(attribute)
        return found

    def _output_shapes(self, node: dict) -> list:
        """MindSpore annotates a node with one unnamed ``tensors`` attribute (``ref_attr_name: "shape:..."``)."""
        for attribute in _list(node, "attribute"):
            attribute = _msg(attribute)
            if str(_value(attribute.get("ref_attr_name")) or "").startswith("shape:"):
                return [_list(_msg(tensor), "dims") for tensor in _list(attribute, "tensors")]
        return []

    def graph(self) -> Dict[str, Any]:
        model = self._model()
        primitives = {}
        for primitive in _list(model, "primitives"):
            primitive = _msg(primitive)
            primitives[_value(primitive.get("name"))] = primitive
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        for number, graph in enumerate(self._graphs()):
            producer: Dict[str, int] = {}
            first = len(nodes)
            known = {_value(_msg(item).get("name")) for key in ("parameter", "input") for item in _list(graph, key)}
            for node in _list(graph, "node"):
                node = _msg(node)
                index = len(nodes)
                raw = _value(node.get("op_type")) or ""
                produced = [_text(v) for v in _list(node, "output")]
                for name in produced:
                    producer[name] = index
                primitive = primitives.get(raw)
                attributes = self._attributes(primitive) if primitive else {}
                if raw != "Constant":
                    attributes.update(self._attributes(node))
                nodes.append(
                    dict(
                        index=index, graph=number, name=_value(node.get("name")), op_type=_op_type(raw),
                        raw_op_type=raw, inputs=[_text(v) for v in _list(node, "input")], outputs=produced,
                        attributes=attributes, output_shapes=self._output_shapes(node),
                    )
                )
            for node in nodes[first:]:
                for name in node["inputs"]:
                    if name in producer:
                        edges.append(dict(producer=producer[name], tensor=name, consumer=node["index"]))
                    elif name not in known:
                        errors.append(f"tensor {name} of node {node['index']} has no source")
            if number == 0:
                parameters = {_value(_msg(t).get("name")) for t in _list(graph, "parameter")}
                inputs = [_value(_msg(v).get("name")) for v in _list(graph, "input")]
                inputs = [name for name in inputs if name not in parameters]
                outputs = [_value(_msg(v).get("name")) for v in _list(graph, "output")]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)

    def regions(self) -> List[Dict[str, Any]]:
        """Fields the shipped schema does not know."""
        base = source_window(self._extraction)[1]
        found = []
        pending = [("model", self._model())]
        while pending:
            path, message = pending.pop()
            for item in message.get(UNKNOWN_FIELDS, []):
                found.append(
                    dict(
                        kind="opaque", name=f"{path}.field_{item['number']}", offset=item["offset"] - base,
                        length=item["length"], evidence="field absent from mind_ir.proto",
                    )
                )
            for name, items in message.items():
                if name in (UNKNOWN_FIELDS, "raw_data"):
                    continue
                for item in items if isinstance(items, list) else [items]:
                    if isinstance(item, pparse.Node) and isinstance(_value(item), dict):
                        pending.append((f"{path}.{name}", _value(item)))
        return sorted(found, key=lambda region: region["offset"])
