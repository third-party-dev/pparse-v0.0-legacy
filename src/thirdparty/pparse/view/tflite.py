#!/usr/bin/env python3
"""TFLite view: tensors, graph, provenance and file map over the flatbuffers parse tree.

Layout and evidence: ``docs/formats/FORMAT-tflite.md``. Names (tensor types, operators, option tables,
enums) come from the bundled schema (``data/fbs/tflite/schema.json``), never from hand-written tables.
"""

from __future__ import annotations

from typing import Any, Optional

import logging

log = logging.getLogger(__name__)

import json
import struct
from importlib import resources

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import CONVERSION_METADATA_OPTIONS, TFLITE_METADATA_OPTIONS
from thirdparty.pparse.lazy.flatbuffers.state import extents as fb_extents
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

SCHEMA_NAMESPACE = "thirdparty.pparse.data"
SCHEMA_PATH = "fbs/tflite/schema.json"

# Schema revision 3c: Buffer.offset/size are valid only when offset > 1 (schema.fbs "Buffer").
EXTERNAL_OFFSET_MIN = 2
# builtin_code stored in the legacy byte field once the real code does not fit (schema.fbs "OperatorCode").
PLACEHOLDER_FOR_GREATER_OP_CODES = 127
# Signature of the end-of-central-directory record of a zip appended to the flatbuffer (FORMAT-tflite.md).
ZIP_EOCD = b"PK\x05\x06"
ZIP_LOCAL = b"PK\x03\x04"
ZIP_TAIL_WINDOW = 64 * 1024 + 22
ZIP_MAX_BYTES = 64 * 1024 * 1024

# TensorType name -> (pparse dtype name, bits per element). None bits: no fixed width.
TENSOR_TYPES: dict[str, tuple[Optional[str], Optional[int]]] = {
    "FLOAT32": ("F32", 32),
    "FLOAT16": ("F16", 16),
    "INT32": ("I32", 32),
    "UINT8": ("U8", 8),
    "INT64": ("I64", 64),
    "STRING": ("STRING", None),
    "BOOL": ("BOOL", 8),  # one byte per element (unconfirmed, FORMAT-tflite.md open question)
    "INT16": ("I16", 16),
    "COMPLEX64": ("C64", 64),
    "INT8": ("I8", 8),
    "FLOAT64": ("F64", 64),
    "COMPLEX128": ("C128", 128),
    "UINT64": ("U64", 64),
    "RESOURCE": (None, None),
    "VARIANT": (None, None),
    "UINT32": ("U32", 32),
    "UINT16": ("U16", 16),
    "INT4": ("I4", 4),
    "BFLOAT16": ("BF16", 16),
    "INT2": ("I2", 2),
    "UINT4": ("U4", 4),
    "FLOAT8_E4M3FN": ("F8_E4M3FN", 8),
    "FLOAT8_E5M2": ("F8_E5M2", 8),
}


class _Schema:
    """Enum names of the bundled schema (loaded once). Derived formats (Circle) subclass it with their own path."""

    PATH = SCHEMA_PATH
    NAMESPACE = "tflite"
    _cache: Optional["_Schema"] = None


    def __init__(self) -> None:
        with (resources.files(SCHEMA_NAMESPACE) / self.PATH).open("r") as fobj:
            raw = json.load(fobj)
        self.enums: dict[str, dict[int, str]] = {}
        self.enums_by_index: list[dict[int, str]] = []
        for enum in raw.get("enums", []):
            values = {int(v["value"]): v["name"] for v in enum.get("values", [])}
            self.enums[enum["name"]] = values
            self.enums_by_index.append(values)


    @classmethod
    def get(cls) -> "_Schema":
        if cls._cache is None:
            cls._cache = cls()
        return cls._cache


    def enum(self, name: str) -> dict[int, str]:
        return self.enums[f"{self.NAMESPACE}.{name}"]


def _plain(value: Any, depth: int = 0) -> Any:
    """Loaded node values as plain Python (dicts, lists, scalars); tables beyond a few levels are elided."""
    while isinstance(value, pparse.Node):
        value = value.value
    if isinstance(value, dict):
        if depth > 6:
            return {}
        return {k: _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and not isinstance(value, (bytes, bytearray)):
        return [_plain(v, depth + 1) for v in value]
    return value


def _get(table: dict, name: str, default: Any = None) -> Any:
    """A table field's value (loading nodes), or ``default`` when the field is absent in the file."""
    if name not in table:
        return default
    v = table[name]
    # A table-typed field is a node whose value is the table's node: unwrap until plain.
    while isinstance(v, pparse.Node):
        v = v.value
    return v


class Quantization:
    """``QuantizationParameters`` of a tensor (affine ``f = scale * (q - zero_point)``)."""


    def __init__(self, table: dict) -> None:
        self.scale = list(_get(table, "scale", ()) or ())
        self.zero_point = list(_get(table, "zero_point", ()) or ())
        self.min = list(_get(table, "min", ()) or ())
        self.max = list(_get(table, "max", ()) or ())
        self.quantized_dimension = _get(table, "quantized_dimension", 0)
        details = table.get("details_type")
        self.details_type = details.ctx().type_desc()["name"] if isinstance(details, pparse.Node) else None


    def as_dict(self) -> dict:
        return {
            "scale": self.scale,
            "zero_point": self.zero_point,
            "min": self.min,
            "max": self.max,
            "quantized_dimension": self.quantized_dimension,
            "details": self.details_type,
        }


class Tensor(pparse.Tensor):
    """One ``SubGraph.tensors`` entry with its ``Model.buffers`` entry."""

    SCHEMA = _Schema
    TYPES = TENSOR_TYPES

    # TensorType ids kept for callers of the original view (names come from the schema).
    FLOAT32: int = 0
    FLOAT16: int = 1
    INT32: int = 2
    UINT8: int = 3
    INT64: int = 4
    STRING: int = 5
    BOOL: int = 6
    INT16: int = 7
    COMPLEX64: int = 8
    INT8: int = 9
    FLOAT64: int = 10
    COMPLEX128: int = 11
    UINT64: int = 12
    UINT32: int = 15
    UINT16: int = 16


    def __init__(
        self,
        entry: Any,
        buffer: Any,
        model: Optional["TFLite"] = None,
        index: int = 0,
        buffer_node: Optional[pparse.Node] = None,
    ) -> None:
        self._entry = entry
        self._buffer = buffer
        self._buffer_node = buffer_node
        self._model = model
        self.index = index


    @property
    def name(self) -> Optional[str]:
        return _get(self._entry, "name")


    @property
    def type_id(self) -> int:
        # TensorType defaults to FLOAT32 (0) when absent.
        return int(_get(self._entry, "type", 0))


    @property
    def type_name(self) -> str:
        """Schema name of the ``TensorType`` (``FLOAT32``...), ``TYPE_<id>`` for an id this schema lacks."""
        return self.SCHEMA.get().enum("TensorType").get(self.type_id, f"TYPE_{self.type_id}")


    def get_type(self) -> str:
        """pparse dtype name (``F32``...); raises ``KeyError`` for types without one (RESOURCE, VARIANT, unknown)."""
        dtype = self.TYPES.get(self.type_name, (None, None))[0]
        if dtype is None:
            raise KeyError(self.type_name)
        return dtype


    def get_shape(self) -> list[Any]:
        return list(_get(self._entry, "shape", ()) or ())


    @property
    def shape_signature(self) -> list[int]:
        return list(_get(self._entry, "shape_signature", ()) or ())


    @property
    def buffer_index(self) -> int:
        return int(_get(self._entry, "buffer", 0))


    @property
    def external_buffer_index(self) -> int:
        return int(_get(self._entry, "external_buffer", 0))


    @property
    def is_variable(self) -> bool:
        return bool(_get(self._entry, "is_variable", False))


    @property
    def sparsity(self) -> bool:
        return "sparsity" in self._entry


    @property
    def quantization(self) -> Optional[Quantization]:
        q = _get(self._entry, "quantization")
        return Quantization(q) if isinstance(q, dict) else None


    @property
    def elem_count(self) -> int:
        count = 1
        for dim in self.get_shape():
            count *= max(int(dim), 0)
        return count


    @property
    def nbytes(self) -> Optional[int]:
        """Data length from dtype x shape, ``None`` when the type has no fixed width (STRING, RESOURCE...).

        Sub-byte types use ceil(elements x bits / 8) (packing unconfirmed, FORMAT-tflite.md).
        """
        bits = self.TYPES.get(self.type_name, (None, None))[1]
        if bits is None or self.sparsity:
            return None
        return (self.elem_count * bits + 7) // 8


    def data_ref(self) -> dict:
        """Where the data is: ``kind`` (``inline``, ``external-offset``, ``external-group``, ``none``), offset, length."""
        if self.external_buffer_index:
            ext = self._model._external_buffers()
            entry = ext.get(self.external_buffer_index, {})
            return {
                "kind": "external-group",
                "group": entry.get("group"),
                "offset": entry.get("offset"),
                "length": entry.get("length"),
            }
        buf = self._buffer
        if buf is None:
            return {"kind": "none", "offset": None, "length": 0}
        offset, size = _get(buf, "offset", 0), _get(buf, "size", 0)
        if offset >= EXTERNAL_OFFSET_MIN:
            return {"kind": "external-offset", "offset": offset, "length": size}
        if "data" in buf:
            loc = self._model._buffer_data_location(self._buffer_node.tell())
            return {"kind": "inline", "offset": loc[0], "length": loc[1]}
        return {"kind": "none", "offset": None, "length": 0}


    def get_data_bytes(self) -> Any:
        ref = self.data_ref()
        if ref["kind"] == "inline":
            return self._buffer["data"].value
        if ref["kind"] == "external-offset":
            return self._model._read_at(ref["offset"], ref["length"])
        return b""


    def as_array(self) -> None:
        raise NotImplementedError()


    def as_numpy(self) -> Any:
        # In tflite, if DataLength() is 0, DataAsNumpy returns 0.
        data = self.get_data_bytes()
        if len(data) == 0:
            return 0
        dtype = Tensor.STTYPE_NP_MAP.get(self.get_type())
        if dtype is None:
            raise NotImplementedError(f"no numpy dtype for TFLite {self.type_name}")
        res = numpy.frombuffer(data, dtype=dtype)
        return res.reshape(self.get_shape())


    def as_dict(self) -> dict:
        q = self.quantization
        return {
            "index": self.index,
            "name": self.name,
            "type": self.type_name,
            "dtype": self.TYPES.get(self.type_name, (None, None))[0],
            "shape": self.get_shape(),
            "shape_signature": self.shape_signature,
            "buffer": self.buffer_index,
            "elem_count": self.elem_count,
            "nbytes": self.nbytes,
            "data": self.data_ref(),
            "is_variable": self.is_variable,
            "sparse": self.sparsity,
            "quantization": q.as_dict() if q else None,
        }


class OperatorCode:
    """``Model.operator_codes`` entry."""

    SCHEMA = _Schema


    def __init__(self, table: dict) -> None:
        deprecated = int(_get(table, "deprecated_builtin_code", 0))
        self.builtin_code = self._select(int(_get(table, "builtin_code", 0)), deprecated)
        self.custom_code = _get(table, "custom_code")
        self.version = int(_get(table, "version", 1))
        names = self.SCHEMA.get().enum("BuiltinOperator")
        self.builtin_name = names.get(self.builtin_code, f"OP_{self.builtin_code}")


    @staticmethod
    def _select(extended: int, deprecated: int) -> int:
        # TFLite uses the larger of the two fields (the byte one saturates at 127).
        return max(extended, deprecated)


    @property
    def name(self) -> str:
        if self.builtin_name == "CUSTOM" and self.custom_code:
            return self.custom_code
        return self.builtin_name


# Option-table fields that name another subgraph (FORMAT-tflite.md, "Control flow").
_SUBGRAPH_FIELDS = {
    "subgraph": "call",
    "then_subgraph_index": "then",
    "else_subgraph_index": "else",
    "cond_subgraph_index": "cond",
    "body_subgraph_index": "body",
    "init_subgraph_index": "init",
    "decomposition_subgraph_index": "decomposition",
}


class Operator:
    """One ``SubGraph.operators`` entry."""

    SCHEMA = _Schema


    def __init__(self, index: int, table: dict, codes: list[OperatorCode]) -> None:
        self.index = index
        self._table = table
        self.opcode_index = int(_get(table, "opcode_index", 0))
        self.code: Optional[OperatorCode] = codes[self.opcode_index] if self.opcode_index < len(codes) else None
        self.inputs = list(_get(table, "inputs", ()) or ())
        self.outputs = list(_get(table, "outputs", ()) or ())
        self.intermediates = list(_get(table, "intermediates", ()) or ())
        self.mutating_variable_inputs = list(_get(table, "mutating_variable_inputs", ()) or ())
        self.custom_options = _get(table, "custom_options")
        self.custom_options_format = _get(table, "custom_options_format", 0)
        self.large_custom_options = (
            _get(table, "large_custom_options_offset", 0),
            _get(table, "large_custom_options_size", 0),
        )
        self.options_type: Optional[str] = None
        self.options: dict[str, Any] = {}
        for key in ("builtin_options_type", "builtin_options_2_type"):
            node = table.get(key)
            if isinstance(node, pparse.Node):
                self.options_type = node.ctx().type_desc()["name"].rsplit(".", 1)[-1]
                self.options = self._decode_options(node)


    @property
    def op_type(self) -> str:
        return self.code.name if self.code else f"opcode_{self.opcode_index}"


    @classmethod
    def _decode_options(cls, node: pparse.Node) -> dict[str, Any]:
        """Option table as plain values; enum-typed fields are replaced by their names."""
        desc = node.ctx().type_desc()
        enums = cls.SCHEMA.get().enums_by_index
        fields = {f["name"]: f for f in desc.get("fields", [])}
        out: dict[str, Any] = {}
        for name, value in node.value.items():
            value = _plain(value)
            info = fields.get(name, {}).get("type", {})
            if info.get("base_type", "").lower() in ("byte", "ubyte", "int", "uint") and "index" in info:
                enum = enums[info["index"]] if info["index"] < len(enums) else {}
                value = enum.get(value, value)
            out[name] = value
        return out


    def subgraph_refs(self) -> list[dict]:
        """Subgraphs this operator invokes: ``{"role": "then", "subgraph": 2}``."""
        refs = []
        for name, role in _SUBGRAPH_FIELDS.items():
            if name in self.options and self.options_type != "SubGraph":
                refs.append({"role": role, "subgraph": self.options[name]})
        for i, sg in enumerate(self.options.get("branch_subgraph_indices", ()) or ()):
            refs.append({"role": f"branch{i}", "subgraph": sg})
        return refs


    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "op_type": self.op_type,
            "opcode_index": self.opcode_index,
            "builtin_code": self.code.builtin_code if self.code else None,
            "version": self.code.version if self.code else None,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "intermediates": self.intermediates,
            "options_type": self.options_type,
            "attributes": self.options,
            "custom_options_len": len(self.custom_options) if self.custom_options is not None else 0,
            "subgraphs": self.subgraph_refs(),
        }


class SubGraph:
    """One ``Model.subgraphs`` entry."""

    TENSOR = Tensor
    OPERATOR = Operator


    def __init__(self, index: int, table: dict, model: "TFLite") -> None:
        self.index = index
        self._table = table
        self.name = _get(table, "name")
        self.inputs = list(_get(table, "inputs", ()) or ())
        self.outputs = list(_get(table, "outputs", ()) or ())
        buffers = model._buffers()
        self.tensors: list[Tensor] = []
        for i, t in enumerate(_get(table, "tensors", ()) or ()):
            entry = t.value if isinstance(t, pparse.Node) else t
            b = int(_get(entry, "buffer", 0))
            node = buffers[b] if b < len(buffers) else None
            self.tensors.append(self.TENSOR(entry, node.value if node else None, model, i, node))
        codes = model.operator_codes()
        self.operators: list[Operator] = [
            self.OPERATOR(i, op.value if isinstance(op, pparse.Node) else op, codes)
            for i, op in enumerate(_get(table, "operators", ()) or ())
        ]


    def graph(self) -> dict:
        """Nodes and derived edges (``producer -> tensor -> consumer``)."""
        producers: dict[int, int] = {}
        consumers: dict[int, list[int]] = {}
        for op in self.operators:
            for t in op.outputs:
                producers.setdefault(t, op.index)
            for t in op.inputs:
                if t >= 0:
                    consumers.setdefault(t, []).append(op.index)
        edges = []
        for t in sorted(set(producers) | set(consumers) | set(self.inputs) | set(self.outputs)):
            if t < 0:
                continue
            if t in producers:
                source: Any = {"node": producers[t]}
            elif t in self.inputs:
                source = {"graph_input": True}
            else:
                source = {"constant_or_variable": True}
            edges.append({"tensor": t, "source": source, "consumers": consumers.get(t, []), "graph_output": t in self.outputs})
        return {
            "index": self.index,
            "name": self.name,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "tensors": [{"index": t.index, "name": t.name} for t in self.tensors],
            "nodes": [op.as_dict() for op in self.operators],
            "edges": edges,
        }


class TFLite(View):
    """TFLite models (flatbuffers with the tflite schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.tflite"
    FORMAT = "tflite"
    SUBGRAPH = SubGraph
    OPERATOR_CODE = OperatorCode


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._tensors: dict[str, Tensor] = {}
        self._subgraphs: Optional[list[SubGraph]] = None
        self._codes: Optional[list[OperatorCode]] = None
        self._window: Any = None
        self._zip_info: Any = False  # False: not looked for yet


    def parser_options(self, fname: str) -> dict:
        from pathlib import Path

        return {
            "ext_list": [Path(fname).suffix],
            "pkg_namespace": "thirdparty.pparse.data",
            "relative_path": "fbs/tflite/schema.json",
        }


    # ----- tree access -----
    def _model(self) -> dict:
        return self.root_node().value["root_table"].value


    def _buffers(self) -> list[pparse.Node]:
        return list(_get(self._model(), "buffers", ()) or ())


    def _external_buffers(self) -> dict[int, dict]:
        groups = list(_get(self._model(), "external_buffer_groups", ()) or ())
        names = [_get(g.value if isinstance(g, pparse.Node) else g, "name") for g in groups]
        out = {}
        duplicates = set()
        for e in _get(self._model(), "external_buffers", ()) or ():
            t = e.value if isinstance(e, pparse.Node) else e
            buffer_id = int(_get(t, "id", 0))
            if buffer_id in out:
                duplicates.add(buffer_id)
            gi = int(_get(t, "group", 0))
            out[buffer_id] = {
                "group": names[gi] if gi < len(names) else None,
                "offset": _get(t, "offset", 0),
                "length": _get(t, "length", 0),
                "packing": _get(t, "packing"),
            }
        for buffer_id in duplicates:
            del out[buffer_id]
        return out


    def _after_load(self) -> None:
        self._tensors = {}
        sgs = self.subgraphs()
        if sgs:
            for t in sgs[0].tensors:
                # Keyed by name as before; a later duplicate name replaces the earlier one.
                self._tensors[t.name] = t


    def _source(self) -> Any:
        if self._window is None:
            from thirdparty.pparse.lib.derive import SourceWindow

            self._window = SourceWindow(self._extraction)
        return self._window


    def _read_at(self, offset: int, length: int) -> bytes:
        """Bytes at an extraction-relative ``offset`` (companion data inside this file)."""
        win = self._source()
        end = win.end()
        if end is not None and win.start + offset + length > end:
            raise pparse.EndOfDataException(f"external buffer {offset}+{length} lies outside the file")
        return win.read(win.start + offset, length)


    def _buffer_data_location(self, table_pos: int) -> tuple[int, int]:
        """Extraction-relative ``(offset, length)`` of ``Buffer.data`` of the Buffer table at ``table_pos``.

        ``table_pos`` is a node position, absolute in the extraction's ``Data``.

        Read from the table's own vtable (slot 0) rather than from the vector node: a deferred byte
        vector restarts at its data, a loaded one at its length prefix.
        """
        win = self._source()
        table_pos -= win.start
        vt = table_pos - struct.unpack("<i", win.read(win.start + table_pos, 4))[0]
        slot = struct.unpack("<H", win.read(win.start + vt + 4, 2))[0]
        field = table_pos + slot
        vec = field + struct.unpack("<I", win.read(win.start + field, 4))[0]
        length = struct.unpack("<I", win.read(win.start + vec, 4))[0]
        return vec + 4, length


    # ----- public API -----
    @property
    def version(self) -> int:
        return int(_get(self._model(), "version", 0))


    @property
    def description(self) -> Optional[str]:
        return _get(self._model(), "description")


    def operator_codes(self) -> list[OperatorCode]:
        if self._codes is None:
            self._codes = [
                self.OPERATOR_CODE(c.value if isinstance(c, pparse.Node) else c)
                for c in _get(self._model(), "operator_codes", ()) or ()
            ]
        return self._codes


    def subgraphs(self) -> list[SubGraph]:
        if self._subgraphs is None:
            self._subgraphs = [
                self.SUBGRAPH(i, s.value if isinstance(s, pparse.Node) else s, self)
                for i, s in enumerate(_get(self._model(), "subgraphs", ()) or ())
            ]
        return self._subgraphs


    def tensor_names(self) -> list[str]:
        return list(self._tensors.keys())


    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]


    def signatures(self) -> list[dict]:
        out = []
        for s in _get(self._model(), "signature_defs", ()) or ():
            t = s.value if isinstance(s, pparse.Node) else s

            def tmap(key: str) -> dict[str, int]:
                return {
                    _get(m.value if isinstance(m, pparse.Node) else m, "name"): int(
                        _get(m.value if isinstance(m, pparse.Node) else m, "tensor_index", 0)
                    )
                    for m in _get(t, key, ()) or ()
                }

            out.append(
                {
                    "key": _get(t, "signature_key"),
                    "subgraph": int(_get(t, "subgraph_index", 0)),
                    "inputs": tmap("inputs"),
                    "outputs": tmap("outputs"),
                }
            )
        return out


    def metadata(self) -> dict:
        """Provenance: schema version, description, ``Model.metadata`` entries and signatures."""
        buffers = self._buffers()
        entries = {}
        for m in _get(self._model(), "metadata", ()) or ():
            t = m.value if isinstance(m, pparse.Node) else m
            name = _get(t, "name")
            b = int(_get(t, "buffer", 0))
            raw = b""
            if b < len(buffers):
                buf = buffers[b].value
                if "data" in buf:
                    raw = bytes(buf["data"].value)
            entry: dict[str, Any] = {"buffer": b, "size": len(raw), "raw": raw}
            if name == "min_runtime_version":
                entry["text"] = raw.rstrip(b"\x00").decode("utf-8", "replace")
            options = None
            if len(raw) >= 8 and raw[4:8] == b"M001":
                entry["identifier"] = "M001"
                options = TFLITE_METADATA_OPTIONS  # TFLite Support ModelMetadata (metadata_schema.fbs)
            elif name == "CONVERSION_METADATA" and len(raw) >= 8:
                options = CONVERSION_METADATA_OPTIONS  # converter environment and options (conversion_metadata.fbs)
            if options is not None:
                decoded, errors = fbs.decode(raw, options, name=f"{name}.bin")
                entry["decoded"] = decoded
                if errors:
                    entry["problems"] = [str(error) for error in errors]
            entries[name] = entry
        return {
            "version": self.version,
            "description": self.description,
            "entries": entries,
            "signatures": self.signatures(),
            "operator_codes": [
                {"name": c.name, "builtin_code": c.builtin_code, "version": c.version} for c in self.operator_codes()
            ],
        }


    def graph(self) -> dict:
        """Graph view: every subgraph with nodes, derived edges and signatures."""
        return {
            "format": self.FORMAT,
            "version": self.version,
            "subgraphs": [sg.graph() for sg in self.subgraphs()],
            "signatures": self.signatures(),
        }


    def check_graph(self) -> list[str]:
        """Consistency problems of the graph; an empty list means every check passed."""
        problems: list[str] = []
        sgs = self.subgraphs()
        for sg in sgs:
            n = len(sg.tensors)

            def ok(t: int) -> bool:
                return 0 <= t < n

            for kind, ids in (("input", sg.inputs), ("output", sg.outputs)):
                for t in ids:
                    if not ok(t):
                        problems.append(f"subgraph {sg.index}: graph {kind} {t} out of range")
            produced = set(sg.inputs)
            for op in sg.operators:
                if op.code is None:
                    problems.append(f"subgraph {sg.index} op {op.index}: opcode_index {op.opcode_index} out of range")
                for t in op.inputs:
                    if t != -1 and not ok(t):
                        problems.append(f"subgraph {sg.index} op {op.index}: input {t} out of range")
                    elif t != -1 and t not in produced and not self._has_value(sg.tensors[t]):
                        problems.append(f"subgraph {sg.index} op {op.index}: input {t} has no producer, data or variable")
                for t in op.outputs:
                    if not ok(t):
                        problems.append(f"subgraph {sg.index} op {op.index}: output {t} out of range")
                    else:
                        produced.add(t)
                for ref in op.subgraph_refs():
                    if not 0 <= ref["subgraph"] < len(sgs):
                        problems.append(f"subgraph {sg.index} op {op.index}: {ref['role']} subgraph {ref['subgraph']} out of range")
            for t in sg.outputs:
                if ok(t) and t not in produced and not self._has_value(sg.tensors[t]):
                    problems.append(f"subgraph {sg.index}: output {t} is never produced")
        return problems


    @staticmethod
    def _has_value(tensor: Tensor) -> bool:
        return tensor.is_variable or tensor.data_ref()["kind"] in ("inline", "external-offset", "external-group")


    # ----- appended zip -----
    def appended_zip(self) -> Optional[dict]:
        """The zip appended after the flatbuffer (TFLite Metadata associated files), or ``None``.

        ``{"offset", "length", "entries", "eocd"}`` with extraction-relative numbers. Found from the
        end-of-central-directory record in the last 64 KiB; the member offsets must tile the
        zip (first local header to central directory) or nothing is reported. Zip64 is not handled.
        """
        if self._zip_info is not False:
            return self._zip_info
        self._zip_info = None
        win = self._source()
        end = win.end()
        if end is None:
            return None
        size = end - win.start
        tail_start = max(0, size - ZIP_TAIL_WINDOW)
        tail = win.read(win.start + tail_start, size - tail_start)
        i = tail.rfind(ZIP_EOCD)
        if i < 0 or i + 22 > len(tail):
            return None
        _sig, _disk, _cd_disk, _n_disk, entries, cd_size, cd_offset, comment_len = struct.unpack("<4sHHHHIIH", tail[i : i + 22])
        eocd = tail_start + i
        if eocd + 22 + comment_len != size or cd_offset + cd_size > eocd or entries == 0:
            return None
        cd = win.read(win.start + cd_offset, cd_size)
        if len(cd) != cd_size:
            return None
        starts = []
        pos = 0
        for _ in range(entries):
            if cd[pos : pos + 4] != b"PK\x01\x02" or pos + 46 > len(cd):
                return None
            name_len, extra_len, cmt_len = struct.unpack("<HHH", cd[pos + 28 : pos + 34])
            starts.append(struct.unpack("<I", cd[pos + 42 : pos + 46])[0])
            pos += 46 + name_len + extra_len + cmt_len
        if pos != cd_size:
            return None
        zip_start = min(starts)
        if zip_start >= cd_offset or win.read(win.start + zip_start, 4) != ZIP_LOCAL:
            return None
        self._zip_info = {"offset": zip_start, "length": size - zip_start, "entries": entries, "eocd": eocd}
        return self._zip_info


    def zip_view(self) -> Any:
        """The appended zip parsed by the zip parser (a ``Zip`` view), or ``None``."""
        info = self.appended_zip()
        if info is None or info["length"] > ZIP_MAX_BYTES:
            return None
        import io

        from thirdparty.pparse.view.zip import Zip

        win = self._source()
        data = win.read(win.start + info["offset"], info["length"])
        return Zip().from_bytesio(io.BytesIO(data), fname="appended.zip")


    # ----- file map -----
    def file_map(self) -> list[dict]:
        """Regions in file order, every byte named (interim shape, ``pparse-regions``).

        ``kind``: ``structure`` (flatbuffers vtables, tables, strings and vectors, from each object's own extent),
        ``data`` (inline tensor buffers), ``external`` (``Buffer.offset/size``), ``embedded`` (appended zip),
        ``padding`` (uniform fill, e.g. alignment between objects), ``opaque`` (anything else). Loads the whole
        tree except large deferred byte vectors.
        """
        win = self._source()
        end = win.end()
        if end is None:
            raise pparse.EndOfDataException("file size is not known yet")
        size = end - win.start
        data: list[tuple[int, int, str]] = []
        external: list[tuple[int, int, str]] = []
        for i, node in enumerate(self._buffers()):
            buf = node.value
            offset, bsize = _get(buf, "offset", 0), _get(buf, "size", 0)
            if offset >= EXTERNAL_OFFSET_MIN:
                external.append((offset, bsize, f"buffer[{i}].external"))
            elif "data" in buf:
                off, length = self._buffer_data_location(node.tell())
                if length:
                    data.append((off, length, f"buffer[{i}].data"))
        zip_info = self.appended_zip()
        outside = [(o, n, name) for o, n, name in external if o + n <= size]
        starts = [o for o, _n, _name in outside] + ([zip_info["offset"]] if zip_info else [])
        fb_end = min(starts + [size])
        regions: list[dict] = [
            {"kind": "structure", "name": "root offset + file identifier", "offset": 0, "length": 8, "evidence": "E3"}
        ]
        pieces = sorted(d for d in data if d[0] + d[1] <= fb_end)
        regions.extend(self._flatbuffer_regions(8, fb_end, pieces))
        tail = sorted(outside + ([(zip_info["offset"], zip_info["length"], "appended zip")] if zip_info else []))
        cursor = fb_end
        for off, length, name in tail:
            if off > cursor:
                regions.append(self._gap(cursor, off - cursor))
            kind = "embedded" if name == "appended zip" else "external"
            region = {"kind": kind, "name": name, "offset": off, "length": length, "evidence": "E3" if kind == "embedded" else "E1"}
            if kind == "embedded":
                region["format"] = "zip"
            regions.append(region)
            cursor = max(cursor, off + length)
        if cursor < size:
            regions.append(self._gap(cursor, size - cursor))
        return regions


    def _flatbuffer_regions(self, start: int, end: int, pieces: list[tuple[int, int, str]]) -> list[dict]:
        """``[start, end)`` as buffer data, merged runs of flatbuffers objects, and the holes between them."""
        try:
            base = self._source().start  # extents are offsets in the data; the map is relative to the model
            objects = [(e["offset"] - base, e["offset"] - base + e["length"]) for e in fb_extents(self.root_node()) if e["kind"] != "root offset"]
        except (pparse.UnsupportedFormatException, pparse.EndOfDataException, ValueError):
            objects = None
        if objects is None:  # the tree cannot be walked: the bytes between buffers stay one structure lump each
            regions, cursor = [], start
            for off, length, name in pieces:
                if off > cursor:
                    regions.append({"kind": "structure", "name": "flatbuffers tables", "offset": cursor, "length": off - cursor, "evidence": "E2"})
                regions.append({"kind": "data", "name": name, "offset": off, "length": length, "evidence": "E3"})
                cursor = max(cursor, off + length)
            if end > cursor:
                regions.append({"kind": "structure", "name": "flatbuffers tables", "offset": cursor, "length": end - cursor, "evidence": "E2"})
            return regions
        events: dict[int, list[int]] = {start: [0, 0], end: [0, 0]}
        for a, b in objects:
            a, b = max(a, start), min(b, end)
            if a < b:
                events.setdefault(a, [0, 0])[0] += 1
                events.setdefault(b, [0, 0])[0] -= 1
        names = {}
        for off, length, name in pieces:
            events.setdefault(off, [0, 0])[1] += 1
            events.setdefault(off + length, [0, 0])[1] -= 1
            names[off] = name
        segments: list[list] = []  # [kind, name, offset, end]; data wins over the vector that holds it
        in_objects = in_data = 0
        name = None
        points = sorted(events)
        for p, q in zip(points, points[1:]):
            in_objects += events[p][0]
            in_data += events[p][1]
            name = names.get(p, name)
            if q <= start or p >= end:
                continue
            kind, label = ("data", name) if in_data else ("structure", "flatbuffers objects") if in_objects else ("gap", None)
            if segments and segments[-1][:2] == [kind, label] and segments[-1][3] == p:
                segments[-1][3] = q
            else:
                segments.append([kind, label, p, q])
        regions = []
        for kind, label, p, q in segments:
            if kind == "gap":
                regions.append(self._gap(p, q - p))
            else:
                regions.append({"kind": kind, "name": label, "offset": p, "length": q - p, "evidence": "E3"})
        return regions


    def _gap(self, offset: int, length: int) -> dict:
        """A hole between known regions: ``padding`` when it is one fill byte, else ``opaque``."""
        win = self._source()
        sample = win.read(win.start + offset, min(length, 1 << 20))
        fill = sample[:1]
        if sample and sample.count(fill) == len(sample) and length <= len(sample):
            return {"kind": "padding", "name": "padding", "offset": offset, "length": length, "fill": fill[0], "evidence": "E3"}
        return {"kind": "opaque", "name": "unparsed", "offset": offset, "length": length, "evidence": "E0"}


    def coverage(self) -> dict:
        """Bytes per region kind and the fraction understood (everything but ``opaque``)."""
        regions = self.file_map()
        by_kind: dict[str, int] = {}
        for r in regions:
            by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + r["length"]
        total = sum(by_kind.values())
        known = total - by_kind.get("opaque", 0)
        return {"total": total, "by_kind": by_kind, "known": known, "fraction": (known / total) if total else 1.0}
