#!/usr/bin/env python3
"""TOSA view: tensors, graph and provenance over the flatbuffers parse tree.

Layout and evidence: ``docs/formats/FORMAT-tosa.md``. Enum names (``Op``, ``DType``) come from the
bundled schema (``data/fbs/tosa/schema.json``), never from hand-written tables. Edges are by tensor
name: ``TosaOperator.inputs/outputs`` resolve to ``TosaTensor.name`` of the same basic block.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import TOSA_OPTIONS
from thirdparty.pparse.view.base import View

SCHEMA_NAMESPACE = "thirdparty.pparse.data"
SCHEMA_PATH = "fbs/tosa/schema.json"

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
    """Enum names of the bundled schema (loaded once)."""

    _cache: Optional["_Schema"] = None

    def __init__(self) -> None:
        with (resources.files(SCHEMA_NAMESPACE) / SCHEMA_PATH).open("r") as fobj:
            raw = json.load(fobj)
        self.names: list[str] = [e["name"].rsplit(".", 1)[-1] for e in raw.get("enums", [])]
        self.enums: dict[str, dict[int, str]] = {
            name: {int(v["value"]): v["name"] for v in e.get("values", [])}
            for name, e in zip(self.names, raw.get("enums", []))
        }

    @classmethod
    def get(cls) -> "_Schema":
        if cls._cache is None:
            cls._cache = cls()
        return cls._cache


def _plain(value: Any, depth: int = 0) -> Any:
    """Loaded node values as plain Python; tables beyond a few levels are elided."""
    while isinstance(value, pparse.Node):
        value = value.value
    if isinstance(value, dict):
        return {} if depth > 6 else {k: _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    return value


def _get(table: dict, name: str, default: Any = None) -> Any:
    v = table.get(name, default)
    while isinstance(v, pparse.Node):
        v = v.value
    return v


def _strings(table: dict, name: str) -> list[str]:
    """A ``[string]`` field as plain strings (the parse tree holds one node per element)."""
    return [_plain(v) for v in (_get(table, name, ()) or ())]


def _table(entry: Any) -> dict:
    return entry.value if isinstance(entry, pparse.Node) else entry


class Tensor(pparse.Tensor):
    """One ``TosaBasicBlock.tensors`` entry. Constants carry ``data`` inline."""

    def __init__(self, entry: dict, index: int) -> None:
        self._entry = entry
        self.index = index

    @property
    def name(self) -> Optional[str]:
        return _get(self._entry, "name")

    @property
    def type_id(self) -> int:
        return int(_get(self._entry, "type", 0))

    @property
    def type_name(self) -> str:
        return _Schema.get().enums["DType"].get(self.type_id, f"TYPE_{self.type_id}")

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

    def __init__(self, index: int, table: dict) -> None:
        self.index = index
        self.op_id = int(_get(table, "op", 0))
        self.op_type = _Schema.get().enums["Op"].get(self.op_id, f"OP_{self.op_id}")
        self.inputs = _strings(table, "inputs")
        self.outputs = _strings(table, "outputs")
        self.attribute_type: Optional[str] = None
        self.attributes: dict[str, Any] = {}
        node = table.get("attribute_type")
        if isinstance(node, pparse.Node):
            desc = node.ctx().type_desc()
            self.attribute_type = desc["name"].rsplit(".", 1)[-1]
            enums = _Schema.get().enums
            fields = {f["name"]: f for f in desc.get("fields", [])}
            for name, value in node.value.items():
                value = _plain(value)
                info = fields.get(name, {}).get("type", {})
                if info.get("base_type", "").lower() in ("byte", "ubyte", "int", "uint") and "index" in info:
                    names = _Schema.get().names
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

    def __init__(self, region: str, table: dict) -> None:
        self.region = region
        self.name = _get(table, "name")
        self.inputs = _strings(table, "inputs")
        self.outputs = _strings(table, "outputs")
        self.tensors = [Tensor(_table(t), i) for i, t in enumerate(_get(table, "tensors", ()) or ())]
        self.operators = [Operator(i, _table(o)) for i, o in enumerate(_get(table, "operators", ()) or ())]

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

    def _graph_table(self) -> dict:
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
                    out.append(Block(_get(rt, "name"), _table(block)))
            self._blocks = out
        return self._blocks

    def tensors(self) -> list[Tensor]:
        return [t for b in self.blocks() for t in b.tensors]

    def metadata(self) -> dict:
        """Provenance: only the ``Version`` table exists in the schema."""
        return {"tosa_version": self.version}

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
