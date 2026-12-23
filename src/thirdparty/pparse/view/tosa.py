#!/usr/bin/env python3
"""TOSA view: tensors, graph and provenance over the flatbuffers parse tree.

Layout and evidence: ``docs/formats/FORMAT-tosa.md``. Enum names (``Op``, ``DType``) come from the
bundled schema of the file's version (``data/fbs/tosa/schema.json`` for 1.x, ``schema_v0.json`` for 0.80), never
from hand-written tables. Edges are by tensor name: ``TosaOperator.inputs/outputs`` resolve to ``TosaTensor.name``
of the same basic block. The ``flatc --json`` rendering is read through ``lazy/tosa_json``; there enums are names.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import TOSA_OPTIONS, tosa_options, tosa_version
from thirdparty.pparse.lazy.tosa_json.state import resolve
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

SCHEMA_NAMESPACE = "thirdparty.pparse.data"
SCHEMA_PATH = "fbs/tosa/schema.json"
JSON_MODULE = "thirdparty.pparse.lazy.tosa_json"
TOSA_V0_PATH = "fbs/tosa/schema_v0.json"

# DType name -> (pparse dtype name, bits per element). None: no registry dtype / no fixed width.
# INT4 packing, INT48 width and SHAPE data are open questions (FORMAT-tosa.md); nbytes is then None.
DTYPES: dict[str, tuple[Optional[str], Optional[int]]] = {
    "UNKNOWN": (None, None),
    "BOOL": ("BOOL", 8),
    "UINT8": ("U8", 8),
    "INT4": ("I4", None),
    "INT8": ("I8", 8),
    "INT16": ("I16", 16),
    "INT32": ("I32", 32),
    "INT48": (None, None),
    "FP32": ("F32", 32),
    "UINT16": ("U16", 16),
    "FP16": ("F16", 16),
    "BF16": ("BF16", 16),
    "SHAPE": (None, None),
    "FP8E4M3": ("F8_E4M3FN", 8),
    "FP8E5M2": ("F8_E5M2", 8),
}


class _Schema:
    """Enum names of a bundled schema (each loaded once)."""

    _cache: dict[str, "_Schema"] = {}

    def __init__(self, path: str = SCHEMA_PATH) -> None:
        with (resources.files(SCHEMA_NAMESPACE) / path).open("r") as fobj:
            raw = json.load(fobj)
        self.names: list[str] = [e["name"].rsplit(".", 1)[-1] for e in raw.get("enums", [])]
        self.enums: dict[str, dict[int, str]] = {
            name: {int(v["value"]): v["name"] for v in e.get("values", [])}
            for name, e in zip(self.names, raw.get("enums", []))
        }

    @classmethod
    def get(cls, path: str = SCHEMA_PATH) -> "_Schema":
        if path not in cls._cache:
            cls._cache[path] = cls(path)
        return cls._cache[path]


def _plain(value: Any, depth: int = 0) -> Any:
    """Loaded node values as plain Python; tables beyond a few levels are elided."""
    value = resolve(value)
    if isinstance(value, dict):
        return {} if depth > 6 else {k: _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    return value


def _get(table: dict, name: str, default: Any = None) -> Any:
    return resolve(table.get(name, default))


def _strings(table: dict, name: str) -> list[str]:
    """A ``[string]`` field as plain strings (the parse tree holds one node per element)."""
    return [_plain(v) for v in (_get(table, name, ()) or ())]


def _table(entry: Any) -> dict:
    return resolve(entry)


class Tensor(pparse.Tensor):
    """One ``TosaBasicBlock.tensors`` entry. Constants carry ``data`` inline."""

    def __init__(self, entry: dict, index: int, schema: Optional[_Schema] = None) -> None:
        self._entry = entry
        self.index = index
        self._schema = schema or _Schema.get()

    @property
    def name(self) -> Optional[str]:
        return _get(self._entry, "name")

    @property
    def type_id(self) -> int:
        raw = _get(self._entry, "type", 0)
        if isinstance(raw, str):  # JSON form: the enum name
            return {name: value for value, name in self._schema.enums["DType"].items()}.get(raw, -1)
        return int(raw)

    @property
    def type_name(self) -> str:
        raw = _get(self._entry, "type", 0)
        return raw if isinstance(raw, str) else self._schema.enums["DType"].get(self.type_id, f"TYPE_{self.type_id}")

    def get_type(self) -> str:
        dtype = DTYPES.get(self.type_name, (None, None))[0]
        if dtype is None:
            raise KeyError(self.type_name)
        return dtype

    def get_shape(self) -> list[int]:
        return list(_get(self._entry, "shape", ()) or ())

    @property
    def is_unranked(self) -> bool:
        return bool(_get(self._entry, "is_unranked", False))

    @property
    def is_variable(self) -> bool:
        return bool(_get(self._entry, "variable", False))

    @property
    def elem_count(self) -> int:
        count = 1
        for dim in self.get_shape():
            count *= max(int(dim), 0)
        return count

    @property
    def nbytes(self) -> Optional[int]:
        """Declared data length from dtype x shape; ``None`` for types without a known width."""
        bits = DTYPES.get(self.type_name, (None, None))[1]
        if bits is None or self.is_unranked:
            return None
        return (self.elem_count * bits + 7) // 8

    @property
    def has_data(self) -> bool:
        return "data" in self._entry

    @property
    def data(self) -> Optional[bytes]:
        d = _get(self._entry, "data")
        if isinstance(d, list):  # JSON form: a list of byte values
            d = [resolve(v) for v in d]
            if not all(isinstance(v, int) and 0 <= v < 256 for v in d):
                raise pparse.UnsupportedFormatException(f"tensor {self.name} data is not a list of bytes")
        return bytes(d) if d is not None else None

    def as_dict(self) -> dict:
        data = self.data
        return {
            "index": self.index,
            "name": self.name,
            "dtype": self.type_name,
            "shape": self.get_shape(),
            "unranked": self.is_unranked,
            "variable": self.is_variable,
            "constant": self.has_data,
            "data_len": None if data is None else len(data),
            "nbytes": self.nbytes,
        }


class Operator:
    """One ``TosaBasicBlock.operators`` entry."""

    def __init__(self, index: int, table: dict, schema: Optional[_Schema] = None) -> None:
        schema = schema or _Schema.get()
        self.index = index
        raw = _get(table, "op", 0)
        ops = schema.enums["Op"]
        if isinstance(raw, str):  # JSON form
            self.op_type = raw
            self.op_id = {name: value for value, name in ops.items()}.get(raw, -1)
        else:
            self.op_id = int(raw)
            self.op_type = ops.get(self.op_id, f"OP_{self.op_id}")
        self.inputs = _strings(table, "inputs")
        self.outputs = _strings(table, "outputs")
        self.attribute_type: Optional[str] = None
        self.attributes: dict[str, Any] = {}
        node = table.get("attribute_type")
        if isinstance(resolve(node), str):  # JSON form: the union member name and a plain object
            self.attribute_type = resolve(node)
            self.attributes = _plain(table.get("attribute", {})) or {}
        elif isinstance(node, pparse.Node):
            desc = node.ctx().type_desc()
            self.attribute_type = desc["name"].rsplit(".", 1)[-1]
            enums = schema.enums
            fields = {f["name"]: f for f in desc.get("fields", [])}
            for name, value in node.value.items():
                value = _plain(value)
                info = fields.get(name, {}).get("type", {})
                if info.get("base_type", "").lower() in ("byte", "ubyte", "int", "uint") and "index" in info:
                    names = schema.names
                    if info["index"] < len(names):
                        value = enums[names[info["index"]]].get(value, value)
                self.attributes[name] = value

    def subgraph_refs(self) -> list[dict]:
        """Basic blocks this operator invokes, by name (CondIf, WhileLoop)."""
        roles = {"then_graph": "then", "else_graph": "else", "cond_graph": "cond", "body_graph": "body"}
        return [{"role": r, "block": self.attributes[k]} for k, r in roles.items() if k in self.attributes]

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "op_type": self.op_type,
            "op_id": self.op_id,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "attribute_type": self.attribute_type,
            "attributes": self.attributes,
            "blocks": self.subgraph_refs(),
        }


class Block:
    """One ``TosaBasicBlock`` with its region name."""

    def __init__(self, region: str, table: dict, schema: Optional[_Schema] = None) -> None:
        self.region = region
        self.name = _get(table, "name")
        self.inputs = _strings(table, "inputs")
        self.outputs = _strings(table, "outputs")
        self.tensors = [Tensor(_table(t), i, schema) for i, t in enumerate(_get(table, "tensors", ()) or ())]
        self.operators = [Operator(i, _table(o), schema) for i, o in enumerate(_get(table, "operators", ()) or ())]

    @property
    def qualified_name(self) -> str:
        return f"{self.region}/{self.name}"

    def graph(self) -> dict:
        """Nodes and derived edges (``producer -> tensor -> consumer``), by tensor name."""
        producers: dict[str, int] = {}
        consumers: dict[str, list[int]] = {}
        for op in self.operators:
            for t in op.outputs:
                producers.setdefault(t, op.index)
            for t in op.inputs:
                consumers.setdefault(t, []).append(op.index)
        edges = []
        for t in sorted(set(producers) | set(consumers) | set(self.inputs) | set(self.outputs)):
            if t in producers:
                source: Any = {"node": producers[t]}
            elif t in self.inputs:
                source = {"graph_input": True}
            else:
                source = {"constant_or_variable": True}
            edges.append({"tensor": t, "source": source, "consumers": consumers.get(t, []), "graph_output": t in self.outputs})
        return {
            "name": self.qualified_name,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "tensors": [t.as_dict() for t in self.tensors],
            "nodes": [op.as_dict() for op in self.operators],
            "edges": edges,
        }


class Tosa(View):
    """TOSA graphs (flatbuffers with the tosa schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.tosa"
    PARSER_OPTIONS = TOSA_OPTIONS

    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._blocks: Optional[list[Block]] = None
        self._options: dict = dict(TOSA_OPTIONS)

    def from_data(self, data: Any, fname: Optional[str] = None, recursion: Any = None) -> Any:
        """Choose the parser from the head: JSON form, or FlatBuffers with the schema of the file's version."""
        self._blocks = None
        head = bytes(data.open().peek(64 * 1024))
        is_json = head.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] == b"{"
        self.PARSER_MODULE = JSON_MODULE if is_json else type(self).PARSER_MODULE
        self.RESULT_KEY = "tosa_json" if is_json else type(self).RESULT_KEY
        self._options = {} if is_json else tosa_options(tosa_version(head))
        return super().from_data(data, fname=fname, recursion=recursion)

    def parser_options(self, fname: str) -> dict:
        return dict(self._options)

    @property
    def is_json(self) -> bool:
        return self.RESULT_KEY == "tosa_json"

    @property
    def schema(self) -> _Schema:
        """The enum tables of the schema this file is read with (for the JSON form: from its version)."""
        if self.is_json:
            major = resolve(resolve(resolve(self.root_node().value["json"]).get("version", {})).get("_major"))
            return _Schema.get(tosa_options((major, 0, 0) if isinstance(major, int) else None)["relative_path"])
        return _Schema.get(self._options["relative_path"])

    def _graph_table(self) -> dict:
        if self.is_json:
            return resolve(self.root_node().value["json"])
        return self.root_node().value["root_table"].value

    @property
    def version(self) -> dict:
        v = _get(self._graph_table(), "version", {}) or {}
        # Int slots default to -1 and _draft to true when absent (tosa.fbs "Version").
        return {
            "major": _get(v, "_major", -1),
            "minor": _get(v, "_minor", -1),
            "patch": _get(v, "_patch", -1),
            "draft": _get(v, "_draft", True),
        }

    def blocks(self) -> list[Block]:
        if self._blocks is None:
            out = []
            for region in _get(self._graph_table(), "regions", ()) or ():
                rt = _table(region)
                for block in _get(rt, "blocks", ()) or ():
                    out.append(Block(_get(rt, "name"), _table(block), self.schema))
            self._blocks = out
        return self._blocks

    def tensors(self) -> list[Tensor]:
        return [t for b in self.blocks() for t in b.tensors]

    def metadata(self) -> dict:
        """Provenance: only the ``Version`` table exists in the schema."""
        return {"tosa_version": self.version, "schema": "0.80" if self.schema is _Schema.get(TOSA_V0_PATH) else "1.x", "form": "json" if self.is_json else "flatbuffers"}

    def regions(self) -> list[dict]:
        """The file map (interim ``pparse-regions`` shape): FlatBuffers objects, constant payloads, padding."""
        window = SourceWindow(self._extraction)
        if self.is_json:
            _, _, size = source_window(self._extraction)
            if size is None:
                raise pparse.EndOfDataException("file size is not known yet")
            return [dict(kind="structure", name="flatc JSON document", offset=0, length=size, evidence="E5: the JSON parser reads it whole")]
        found, _ = fbs.extents(window, self.root_node().ctx().parser().schema)
        return fbs.file_map(window, found)

    def coverage(self) -> dict:
        return fbs.coverage(self.regions())

    def graph(self) -> dict:
        return {"format": "tosa", "version": self.version, "blocks": [b.graph() for b in self.blocks()]}

    def check_graph(self) -> list[str]:
        """Consistency problems of the graph; an empty list means every check passed."""
        problems: list[str] = []
        names = {b.qualified_name for b in self.blocks()} | {b.name for b in self.blocks()}
        for b in self.blocks():
            known = {t.name for t in b.tensors}
            produced = set(b.inputs)
            for kind, ids in (("input", b.inputs), ("output", b.outputs)):
                for t in ids:
                    if t not in known:
                        problems.append(f"{b.qualified_name}: graph {kind} {t!r} has no tensor")
            for op in b.operators:
                where = f"{b.qualified_name} op {op.index} ({op.op_type})"
                for t in op.inputs:
                    if t not in known:
                        problems.append(f"{where}: input {t!r} has no tensor")
                    elif t not in produced and not any(x.name == t and (x.has_data or x.is_variable) for x in b.tensors):
                        problems.append(f"{where}: input {t!r} has no producer, data or variable")
                for t in op.outputs:
                    if t not in known:
                        problems.append(f"{where}: output {t!r} has no tensor")
                    produced.add(t)
                for ref in op.subgraph_refs():
                    if ref["block"] not in names:
                        problems.append(f"{where}: {ref['role']} block {ref['block']!r} not found")
            for t in b.outputs:
                if t in known and t not in produced:
                    problems.append(f"{b.qualified_name}: output {t!r} is never produced")
        return problems
