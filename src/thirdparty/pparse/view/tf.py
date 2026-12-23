"""TensorFlow graphs (SavedModel, MetaGraphDef, GraphDef) with their constants, and the variables of the checkpoint beside them."""

from __future__ import annotations

import os
from math import prod
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

# types.proto: DataType -> (name without DT_, dtype, bytes per element, NumPy code, TensorProto field)
_TYPES = {
    1: ("FLOAT", "F32", 4, "<f4", "float_val"), 2: ("DOUBLE", "F64", 8, "<f8", "double_val"), 3: ("INT32", "I32", 4, "<i4", "int_val"),
    4: ("UINT8", "U8", 1, "u1", "int_val"), 5: ("INT16", "I16", 2, "<i2", "int_val"), 6: ("INT8", "I8", 1, "i1", "int_val"),
    7: ("STRING", "STRING", None, None, "string_val"), 8: ("COMPLEX64", "C64", 8, "<c8", "scomplex_val"),
    9: ("INT64", "I64", 8, "<i8", "int64_val"), 10: ("BOOL", "BOOL", 1, "?", "bool_val"),
    11: ("QINT8", "I8", 1, "i1", "int_val"), 12: ("QUINT8", "U8", 1, "u1", "int_val"), 13: ("QINT32", "I32", 4, "<i4", "int_val"),
    14: ("BFLOAT16", "BF16", 2, "<u2", "half_val"), 15: ("QINT16", "I16", 2, "<i2", "int_val"), 16: ("QUINT16", "U16", 2, "<u2", "int_val"),
    17: ("UINT16", "U16", 2, "<u2", "int_val"), 18: ("COMPLEX128", "C128", 16, "<c16", "dcomplex_val"),
    19: ("HALF", "F16", 2, "<f2", "half_val"), 20: ("RESOURCE", "RESOURCE", None, None, "resource_handle_val"),
    21: ("VARIANT", "VARIANT", None, None, "variant_val"), 22: ("UINT32", "U32", 4, "<u4", "uint32_val"),
    23: ("UINT64", "U64", 8, "<u8", "uint64_val"),
}  # fmt: skip
_CODES = {f"DT_{row[0]}": code for code, row in _TYPES.items()}
_LISTS = (("s", "text"), ("i", "int"), ("f", "float"), ("b", "bool"), ("type", "type"), ("shape", "shape"), ("tensor", "tensor"), ("func", "func"))
_CHECKPOINT_GRAPH = b"_CHECKPOINTABLE_OBJECT_GRAPH"


def _unwrap(value: Any) -> Any:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def type_name(code: Any) -> str:
    """The registry dtype name of a DataType; reference types (100 more) keep a ``_REF`` suffix."""
    if isinstance(code, int) and code > 100:  # one level only: a file may hold any integer here
        row = _TYPES.get(code - 100)
        return (row[1] if row else f"DT {code - 100}") + "_REF"
    row = _TYPES.get(code)
    return row[1] if row else f"DT {code}"


class Message:
    """One interface to a binary message (a dict of fields) and a text one (a list of records)."""

    def __init__(self, value: Any) -> None:
        value = _unwrap(value)
        self.fields: Dict[str, Any] = value if isinstance(value, dict) else {}
        self.text = isinstance(value, (list, tuple))
        if self.text:
            for record in value:
                if isinstance(record, dict) and "name" in record:
                    self.fields.setdefault(record["name"], []).append(record)

    def all(self, name: str) -> List[Any]:
        """Values of a field, repeated ones in order; messages and byte strings stay nodes."""
        found = self.fields.get(name)
        if found is None:
            return []
        if not self.text:
            values: List[Any] = []
            for item in found if isinstance(found, (list, tuple)) else [found]:
                inner = item._value if isinstance(item, pparse.Node) else None
                values.extend(inner if isinstance(inner, (list, tuple)) else [item])  # a packed run is one node
            return values
        values = []
        for record in found:
            if record["kind"] == "list":
                values.extend(item["value"] for item in _unwrap(record["value"]))
            else:
                values.append(record["value"])
        return values

    def one(self, name: str, default: Any = None) -> Any:
        values = self.all(name)
        return values[-1] if values else default

    def has(self, name: str) -> bool:
        return name in self.fields

    def message(self, name: str) -> "Message":
        return Message(self.one(name, {}))

    def messages(self, name: str) -> List["Message"]:
        return [Message(item) for item in self.all(name)]

    def strings(self, name: str) -> List[str]:
        return [as_text(item) for item in self.all(name)]

    def string(self, name: str) -> str:
        return as_text(self.one(name, ""))

    def ints(self, name: str) -> List[int]:
        return [as_int(item) for item in self.all(name)]

    def int(self, name: str) -> int:
        return as_int(self.one(name, 0))

    def items(self, name: str) -> Iterator[Tuple[str, "Message"]]:
        """A map field with message values."""
        for entry in self.messages(name):
            yield entry.string("key"), entry.message("value")


def as_text(value: Any) -> str:
    value = _unwrap(value)
    return value.decode("utf-8", "surrogateescape") if isinstance(value, bytes) else str(value)


def as_int(value: Any) -> int:
    """Text files write enum names, booleans and hexadecimal numbers."""
    value = _unwrap(value)
    if not isinstance(value, str):
        return int(value)
    if value in ("true", "True", "t"):
        return 1
    if value in ("false", "False", "f"):
        return 0
    if value in _CODES:
        return _CODES[value]
    if value.endswith("_REF") and value[:-4] in _CODES:
        return _CODES[value[:-4]] + 100
    sign, digits = (-1, value[1:]) if value[:1] == "-" else (1, value)
    try:
        return sign * int(digits, 8 if digits[:1] == "0" and digits.isdigit() else 0)
    except ValueError:
        return 0


def as_float(value: Any) -> float:
    value = _unwrap(value)
    return float(value.rstrip("fF") if isinstance(value, str) and "inf" not in value.lower() else value)


def shape_of(shape: Message) -> Optional[List[int]]:
    """``None`` for an unknown rank; ``-1`` for an unknown dimension."""
    if shape.int("unknown_rank"):
        return None
    return [_signed(dim.int("size")) for dim in shape.messages("dim")]


def _signed(value: int, bits: int = 64) -> int:
    return value - (1 << bits) if value > 0 and value >> (bits - 1) else value


def _attribute(value: Message) -> Any:
    if value.has("list"):
        inner = value.message("list")
        for name, kind in _LISTS:
            if inner.has(name):
                return [_scalar(item, kind) for item in inner.all(name)]
        return []
    for name, kind in _LISTS:
        if value.has(name):
            return _scalar(value.one(name), kind)
    return dict(placeholder=value.string("placeholder")) if value.has("placeholder") else None


def _scalar(item: Any, kind: str) -> Any:
    if kind == "text":
        raw = _unwrap(item)
        if isinstance(raw, bytes):
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw
        return raw
    if kind == "int":
        return _signed(as_int(item))
    if kind == "float":
        return as_float(item)
    if kind == "bool":
        return bool(as_int(item))
    if kind == "type":
        return type_name(as_int(item))
    message = Message(item)
    if kind == "shape":
        return shape_of(message)
    if kind == "tensor":
        return dict(tensor=type_name(message.int("dtype")), shape=shape_of(message.message("tensor_shape")))
    return dict(function=message.string("name"))


def split_input(text: str) -> Dict[str, Any]:
    """``node``, ``node:port``, ``node:output:port`` (function bodies) or ``^node`` (control dependency)."""
    control = text[:1] == "^"
    name, _, rest = text[control:].partition(":")
    output, _, port = rest.rpartition(":")
    return dict(node=name, output=output or None, port=int(port) if port.isdigit() else 0, control=control)


class Tf(View):
    """``checkpoint`` is the index file of the variables; by default the one a SavedModel or ``.meta`` file has beside it."""

    PARSER_MODULE = "thirdparty.pparse.lazy.tf"
    RESULT_KEY = "tf"
    DEFAULT_NAME = "graph.pb"

    def __init__(self, checkpoint: Optional[str] = None, extraction: Any = None, tolerant: bool = True) -> None:
        super().__init__(extraction=extraction, tolerant=tolerant)
        self._index = checkpoint
        self._checkpoint: Any = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        """A file, or the directory of a SavedModel."""
        path = str(fpath)
        if os.path.isdir(path):
            names = [os.path.join(path, name) for name in ("saved_model.pb", "saved_model.pbtxt")]
            path = next((name for name in names if os.path.isfile(name)), names[0])
        if self._index is None:
            beside = os.path.join(os.path.dirname(path), "variables", "variables.index")
            if path.endswith(".meta"):
                beside = path[: -len(".meta")] + ".index"
            elif not os.path.basename(path).startswith("saved_model."):
                beside = ""
            self._index = beside if beside and os.path.isfile(beside) else None
        return super().open_fpath(path, recursion=recursion)

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    @property
    def kind(self) -> Optional[str]:
        return self._value().get("kind")

    def message(self) -> Message:
        return Message(self._value().get("message", {}))

    def meta_graphs(self) -> List[Message]:
        if self.kind == "saved_model":
            return self.message().messages("meta_graphs")
        return [self.message()] if self.kind == "meta_graph" else []

    def graph_defs(self) -> List[Message]:
        """The GraphDef of every meta graph, or the only one."""
        if self.kind == "graph":
            return [self.message()]
        return [item.message("graph_def") for item in self.meta_graphs()]

    # ----- graph -----
    def graph(self, index: int = 0) -> Dict[str, Any]:
        """Graph ``index`` (one per meta graph); functions of its library are ``subgraphs`` by name."""
        graphs = self.graph_defs()
        if index >= len(graphs):
            return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[], subgraphs={})
        definition = graphs[index]
        library = definition.message("library")
        subgraphs = {}
        for function in library.messages("function"):
            signature = function.message("signature")
            arguments = [arg.string("name") for arg in signature.messages("input_arg")]
            found = self._nodes(function.messages("node_def"), arguments)
            returned = {entry.string("key"): entry.string("value") for entry in function.messages("ret")}
            known = {node["name"] for node in found["nodes"]} | set(arguments)
            found["errors"] += [
                f"output {key}: {text} has no producer" for key, text in returned.items() if split_input(text)["node"] not in known
            ]
            subgraphs[signature.string("name")] = dict(found, inputs=arguments, outputs=list(returned), returns=returned)
        result = self._nodes(definition.messages("node"), [])
        nodes = result["nodes"]
        used = {item["node"] for node in nodes for item in node["inputs"]}
        inputs = [node["name"] for node in nodes if node["op_type"] in ("Placeholder", "PlaceholderWithDefault")]
        outputs = [node["name"] for node in nodes if node["name"] not in used and node["op_type"] not in ("NoOp", "Const", "Placeholder")]
        for node in nodes + [node for sub in subgraphs.values() for node in sub["nodes"]]:
            for value in node["attributes"].values():
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, dict) and item.get("function") and item["function"] not in subgraphs:
                        result["errors"].append(f"node {node['name']}: function {item['function']} is not in the library")
        signatures = self.signatures(index)
        if signatures:
            names = {node["name"] for node in nodes}
            for name, signature in signatures.items():
                for port in (*signature["inputs"].values(), *signature["outputs"].values()):
                    if port["name"] and split_input(port["name"])["node"] not in names:
                        result["errors"].append(f"signature {name}: {port['name']} is not in the graph")
        return dict(result, inputs=inputs, outputs=outputs, subgraphs=subgraphs)

    @staticmethod
    def _nodes(definitions: List[Message], arguments: List[str]) -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        errors: List[str] = []
        producer: Dict[str, Optional[int]] = dict.fromkeys(arguments)
        for index, item in enumerate(definitions):
            name = item.string("name")
            if name in producer:
                errors.append(f"node {name} is defined twice")
            producer[name] = index
            nodes.append(
                dict(
                    index=index, name=name, op_type=item.string("op"), device=item.string("device"),
                    inputs=[dict(split_input(text), name=text) for text in item.strings("input")],
                    attributes={key: _attribute(value) for key, value in item.items("attr")},
                )
            )
        edges = []
        for node in nodes:
            for position, source in enumerate(node["inputs"]):
                if source["node"] not in producer:
                    errors.append(f"node {node['name']}: input {source['name']} has no producer")
                elif producer[source["node"]] is not None:
                    edges.append(
                        dict(
                            producer=producer[source["node"]], tensor=source["name"], consumer=node["index"], consumer_port=position,
                            kind="control" if source["control"] else "data",
                        )
                    )
        return dict(nodes=nodes, edges=edges, errors=errors)

    def signatures(self, index: int = 0) -> Dict[str, Dict[str, Any]]:
        """Named entry points of a meta graph: which graph tensors are their inputs and outputs."""
        metas = self.meta_graphs()
        if index >= len(metas):
            return {}

        def ports(message: Message, name: str) -> Dict[str, Any]:
            return {
                key: dict(name=info.string("name"), type=type_name(info.int("dtype")), shape=shape_of(info.message("tensor_shape")))
                for key, info in message.items(name)
            }

        return {
            name: dict(method=item.string("method_name"), inputs=ports(item, "inputs"), outputs=ports(item, "outputs"))
            for name, item in metas[index].items("signature_def")
        }

    # ----- tensors -----
    def tensors(self) -> List[Dict[str, Any]]:
        """Constants of the graphs and their functions, then the variables of the checkpoint."""
        found = []
        for number, definition in enumerate(self.graph_defs()):
            groups = [("", definition.messages("node"))]
            for function in definition.message("library").messages("function"):
                groups.append((function.message("signature").string("name") + "/", function.messages("node_def")))
            for prefix, nodes in groups:
                for node in nodes:
                    op = node.string("op")
                    if op == "Const":
                        value = dict(node.items("attr")).get("value")
                        if value is not None and value.has("tensor"):
                            found.append(self._constant(prefix + node.string("name"), number, value.message("tensor")))
                    elif op == "ImmutableConst":
                        found.append(self._mapped(prefix + node.string("name"), number, dict(node.items("attr"))))
        return found + self.variables()

    def _constant(self, name: str, graph: int, tensor: Message) -> Dict[str, Any]:
        code = tensor.int("dtype")
        shape = shape_of(tensor.message("tensor_shape")) or []
        width = _TYPES[code][2] if code in _TYPES else None
        record: Dict[str, Any] = dict(
            name=name, kind="constant", graph=graph, type=type_name(code), type_code=code, shape=shape, elem_count=prod(shape),
            offset=None, nbytes=width * prod(shape) if width else None, storage="values", message=tensor,
        )
        content = tensor.one("tensor_content")
        if content is not None:
            record["storage"] = "content"
            if isinstance(content, pparse.Node):
                reader = content.ctx().reader()
                record["offset"] = reader.start() - SourceWindow(self._extraction).start
                stored = reader.length()
            else:
                stored = len(content)
            if record["nbytes"] is not None and stored != record["nbytes"]:
                record["error"] = f"{stored} bytes stored, {record['nbytes']} expected"
            record["nbytes"] = stored
        return record

    def _mapped(self, name: str, graph: int, attributes: Dict[str, Message]) -> Dict[str, Any]:
        """A constant of a memory-mapped file: a region found by name."""
        code = attributes["dtype"].int("type") if "dtype" in attributes else 0
        shape = shape_of(attributes["shape"].message("shape")) if "shape" in attributes else []
        region = attributes["memory_region_name"].string("s") if "memory_region_name" in attributes else ""
        element = next((item for item in self._value().get("elements", []) if item["name"] == region), None)
        width = _TYPES[code][2] if code in _TYPES else None
        nbytes = width * prod(shape or []) if width else None
        record: Dict[str, Any] = dict(
            name=name, kind="constant", graph=graph, type=type_name(code), type_code=code, shape=shape or [], elem_count=prod(shape or []),
            offset=element and element["offset"], nbytes=nbytes, storage="region", region=region,
        )
        if element is None or (nbytes or 0) > element["length"]:
            record["error"] = f"region {region!r} is missing or too short"
        return record

    def checkpoint(self) -> Any:
        """The variables' checkpoint (``view/tf_checkpoint.py``); ``None`` when there is none."""
        if self._checkpoint is None and self._index is not None:
            from thirdparty.pparse.view.tf_table import TfTable

            table = TfTable(tolerant=self.tolerant).open_fpath(self._index)
            self.errors += table.errors
            found = table.checkpoint()
            self._checkpoint = found if found.tensors else None
        return self._checkpoint

    def variables(self) -> List[Dict[str, Any]]:
        """Checkpoint tensors. ``name`` is the variable's own name where an object graph (TensorFlow 2) gives it."""
        checkpoint = self.checkpoint()
        if checkpoint is None:
            return []
        names = {item["key"]: item["name"] for node in self.checkpoint_objects() for item in node["values"]}
        found = []
        for key, row in checkpoint.tensors.items():
            text = as_text(key)
            record = dict(
                name=names.get(text) or text, kind="variable", key=text, type=type_name(row["dtype"]), type_code=row["dtype"],
                shape=list(row["shape"]), elem_count=prod(row["shape"]), offset=row.get("offset"), nbytes=row.get("size"),
                storage="checkpoint", slices=len(row["parts"]),
            )
            if "shard" in row:
                record["data_file"] = checkpoint.shard_name(row["shard"])
            found.append(record)
        return found

    def checkpoint_objects(self) -> List[Dict[str, Any]]:
        """The TensorFlow 2 object graph stored in the checkpoint: children by name, and the keys of their values."""
        checkpoint = self.checkpoint()
        if checkpoint is None or _CHECKPOINT_GRAPH not in checkpoint.tensors:
            return []
        try:
            raw = checkpoint.tensor(_CHECKPOINT_GRAPH).reshape(-1)[0]
        except (ValueError, IndexError, pparse.UnsupportedFormatException, pparse.EndOfDataException) as error:
            self._record(error)
            return []
        from thirdparty.pparse.lazy.tf.state import _protobuf

        data = _bytes_data(raw)
        root = _protobuf(".tensorflow.TrackableObjectGraph").from_reader(pparse.Range(data.open(), len(raw))).new_result_root()
        root.load()
        found = []
        for node in Message(root).messages("nodes"):
            found.append(
                dict(
                    children={child.string("local_name"): child.int("node_id") for child in node.messages("children")},
                    values=[
                        dict(attribute=item.string("name"), name=item.string("full_name"), key=item.string("checkpoint_key"))
                        for item in node.messages("attributes")
                    ],
                )
            )
        return found

    def tensor_values(self, record: Dict[str, Any]) -> Any:
        """A NumPy array: ``BF16`` widened to float32, strings as ``bytes`` objects."""
        import numpy

        if record["kind"] == "variable":
            return self.checkpoint().tensor(record["key"].encode("utf-8", "surrogateescape"))
        code, shape, count = record["type_code"], record["shape"], record["elem_count"]
        if code not in _TYPES:
            raise ValueError(f"{record['name']}: values of {record['type']} are not decoded")
        _name, _dtype, width, numpy_code, field = _TYPES[code]
        if "error" in record:
            raise ValueError(f"{record['name']}: {record['error']}")
        if record["storage"] == "region":
            window = SourceWindow(self._extraction)
            return self._widen(code, numpy.frombuffer(window.read(window.start + record["offset"], record["nbytes"]), numpy_code)).reshape(shape)
        tensor = record["message"]
        if record["storage"] == "content" and numpy_code is not None:
            raw = _unwrap(tensor.one("tensor_content"))
            return self._widen(code, numpy.frombuffer(raw, numpy_code)).reshape(shape)
        if code == 7:
            values = [_raw(item) for item in tensor.all(field)]
            pad: Any = b""
        elif numpy_code is None:
            raise ValueError(f"{record['name']}: values of {record['type']} are not decoded")
        elif code in (8, 18):
            flat = [as_float(item) for item in tensor.all(field)]
            values, pad = [complex(a, b) for a, b in zip(flat[::2], flat[1::2])], 0
        elif code in (1, 2):
            values, pad = [as_float(item) for item in tensor.all(field)], 0
        elif code in (14, 19):  # raw 16-bit patterns
            words = numpy.array([as_int(item) for item in tensor.all(field)], "<u2")
            values, pad = list(self._widen(code, words.view(numpy_code))), 0
        else:
            values, pad = [as_int(item) for item in tensor.all(field)], 0
            if numpy_code[-2:-1] == "i":
                values = [_signed(value & ((1 << 8 * width) - 1), 8 * width) for value in values]
        if len(values) > count or count > 1 << 28:
            raise ValueError(f"{record['name']}: {len(values)} values for {count} elements")
        # tensor.proto: a constant tensor is stored once, and a missing tail repeats the last value.
        result = numpy.full(count, values[-1] if values else pad, dtype=object if code == 7 else "<f4" if code == 14 else numpy_code)
        if values:
            result[: len(values)] = values
        return result.reshape(shape)

    @staticmethod
    def _widen(code: int, array: Any) -> Any:
        return (array.astype("<u4") << 16).view("<f4") if code == 14 else array

    # ----- provenance and file map -----
    def metadata(self) -> Dict[str, Any]:
        found: Dict[str, Any] = dict(kind=self.kind, encoding=self._value().get("encoding"))
        message = self.message()
        if self.kind == "fingerprint":
            for name in ("saved_model_checksum", "graph_def_program_hash", "signature_def_hash", "saved_object_graph_hash", "checkpoint_hash"):
                found[name] = message.int(name)
            found["uuid"] = message.string("uuid")
            return found
        if self.kind == "saved_model":
            found["schema_version"] = message.int("saved_model_schema_version")
        graphs = []
        for index, definition in enumerate(self.graph_defs()):
            versions = definition.message("versions")
            entry: Dict[str, Any] = dict(producer=versions.int("producer"), min_consumer=versions.int("min_consumer"))
            if self.meta_graphs():
                meta = self.meta_graphs()[index]
                info = meta.message("meta_info_def")
                entry.update(
                    tags=info.strings("tags"), tensorflow_version=info.string("tensorflow_version"),
                    tensorflow_git_version=info.string("tensorflow_git_version"),
                    collections=[item.string("key") for item in meta.messages("collection_def")],
                    signatures=list(self.signatures(index)), has_object_graph=meta.has("object_graph_def"),
                )
            graphs.append(entry)
        found["graphs"] = graphs
        if self._index is not None:
            found["checkpoint"] = self._index
        return found

    def regions(self) -> List[Dict[str, Any]]:
        """The file: tensor bytes, fields the schema does not have, and the message around them."""
        value = self._value()
        window = SourceWindow(self._extraction)
        size = window.remaining(window.start)
        if not value or size is None:
            return []
        marks = []
        for record in self.tensors():
            if record["kind"] == "constant" and record["offset"] is not None and record["nbytes"] and record["storage"] == "content":
                marks.append(dict(kind="data", name=record["name"], offset=record["offset"], length=record["nbytes"], evidence="TensorProto.tensor_content"))
        for item in value.get("elements", []):
            if item["name"] != "memmapped_package://." and item["length"]:
                marks.append(dict(kind="data", name=item["name"], offset=item["offset"], length=item["length"], evidence="directory entry"))
        if value.get("encoding") != "text":
            for item in _unknown(value.get("message"), window.start):
                marks.append(item)
        found, at = [], 0
        for mark in sorted(marks, key=lambda mark: mark["offset"]):
            if mark["offset"] > at:
                found.append(dict(kind="structure", name="message", offset=at, length=mark["offset"] - at, evidence="schema"))
            if mark["offset"] >= at:
                found.append(mark)
                at = mark["offset"] + mark["length"]
        if at < size:
            found.append(dict(kind="structure", name="message", offset=at, length=size - at, evidence="schema"))
        return found

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())


def _raw(item: Any) -> bytes:
    value = _unwrap(item)
    return value if isinstance(value, bytes) else str(value).encode("utf-8", "surrogateescape")


def _bytes_data(raw: bytes) -> Any:
    import io

    return pparse.BytesIoData(bytes_io=io.BytesIO(raw))


def _unknown(root: Any, start: int) -> Iterator[Dict[str, Any]]:
    """Payloads of fields newer than the shipped schema."""
    from thirdparty.pparse.lazy.protobuf.state import UNKNOWN_FIELDS

    work = [root]
    while work:
        value = work.pop()
        if isinstance(value, pparse.Node):
            value = value._value
        if isinstance(value, dict):
            for item in value.get(UNKNOWN_FIELDS, []):
                name = f"unknown field {item['number']}"
                yield dict(kind="opaque", name=name, offset=item["offset"] - start, length=item["length"], evidence="not in the schema")
            work.extend(item for name, item in value.items() if name != UNKNOWN_FIELDS)
        elif isinstance(value, (list, tuple)):
            work.extend(item for item in value if isinstance(item, (pparse.Node, dict)))
