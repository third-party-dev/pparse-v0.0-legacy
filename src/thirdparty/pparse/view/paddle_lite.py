"""Paddle Lite ``.nb`` (P5, docs/formats/FORMAT-paddle.md): header, program, parameters, graph, regions.

``PaddleLite.program()`` reuses the ``PaddleProgram`` graph over the FlatBuffers ``ProgramDesc``; enum values arrive
as names there (``"FP32"``, ``"DENSE_TENSOR"``), so ``vars``/``ops`` are rebuilt for that shape.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.paddle import ATTR_FIELDS, LIST_ATTRS, PaddleProgram, version_text

# ``VarType_.Type`` name (Lite framework.fbs) -> (pparse dtype, item size); the same values as framework.proto.
DTYPES = {
    "BOOL": ("BOOL", 1), "INT16": ("I16", 2), "INT32": ("I32", 4), "INT64": ("I64", 8), "FP16": ("F16", 2),
    "FP32": ("F32", 4), "FP64": ("F64", 8), "SIZE_T": ("U64", 8), "UINT8": ("U8", 1), "INT8": ("I8", 1),
}  # fmt: skip
NON_PARAMETER_KINDS = {"FEED_MINIBATCH", "FETCH_LIST", "RAW"}
NUMPY = {"BOOL": "?", "I16": "<i2", "I32": "<i4", "I64": "<i8", "F16": "<f2", "F32": "<f4", "F64": "<f8", "U64": "<u8", "U8": "u1", "I8": "i1"}


def _table(node: Any) -> Dict[str, Any]:
    value = fbs.unwrap(node)
    return fbs.unwrap(value.get("root_table")) if isinstance(value, dict) else {}


class LiteProgram(PaddleProgram):
    """``PaddleProgram`` over the plain form of a Lite ``ProgramDesc``."""

    def __init__(self, program: Dict[str, Any]) -> None:
        super().__init__()
        self._program = program

    def program(self) -> Dict[str, Any]:
        return self._program

    def _blocks(self) -> List[Dict[str, Any]]:
        return [b for b in self._program.get("blocks") or [] if isinstance(b, dict)]

    def blocks(self) -> List[Dict[str, Any]]:
        return [
            {"idx": b.get("idx", i), "parent_idx": b.get("parent_idx", 0), "forward_block_idx": b.get("forward_block_idx", -1),
             "var_count": len(b.get("vars") or []), "op_count": len(b.get("ops") or [])}
            for i, b in enumerate(self._blocks())
        ]  # fmt: skip

    def _block(self, index: int) -> Dict[str, Any]:
        return self._blocks()[index]

    def vars(self, block: int = 0) -> List[Dict[str, Any]]:
        out = []
        for var in self._block(block).get("vars") or []:
            vtype = var.get("type") or {}
            desc = (vtype.get("dense_tensor") or {}).get("tensor") or vtype.get("selected_rows")
            code = desc.get("data_type", "BOOL") if desc is not None else None
            out.append(
                {
                    "name": var.get("name"), "kind": vtype.get("type", "BOOL"), "persistable": bool(var.get("persistable")),
                    "need_check_feed": bool(var.get("need_check_feed")), "is_parameter": False,
                    "dtype": DTYPES.get(code, (None,))[0] if desc is not None else None,
                    "dims": list(desc.get("dims") or []) if desc is not None else None,
                }
            )  # fmt: skip
        return out

    def ops(self, block: int = 0) -> List[Dict[str, Any]]:
        out = []
        for index, op in enumerate(self._block(block).get("ops") or []):
            out.append(
                {
                    "index": index,
                    "type": op.get("type"),
                    "inputs": {v.get("parameter"): list(v.get("arguments") or []) for v in op.get("inputs") or []},
                    "outputs": {v.get("parameter"): list(v.get("arguments") or []) for v in op.get("outputs") or []},
                    "attrs": {a.get("name"): self._lite_attr(a) for a in op.get("attrs") or []},
                    "is_target": bool(op.get("is_target")),
                }
            )
        return out

    @staticmethod
    def _lite_attr(attr: Dict[str, Any]) -> Any:
        kind = attr.get("type", "INT")  # absent = the enum default, INT
        key = ATTR_FIELDS.get(kind if isinstance(kind, str) else "")
        if key is None:
            return None
        if kind in LIST_ATTRS:
            return list(attr.get(key) or [])
        value = attr.get(key)
        if value is None:  # FlatBuffers scalar defaults are not stored
            value = {"STRING": "", "FLOAT": 0.0, "FLOAT64": 0.0, "BOOLEAN": False}.get(kind, 0)
        return bool(value) if kind == "BOOLEAN" else value

    def persistable(self) -> List[Dict[str, Any]]:
        out = [
            {"name": v["name"], "dtype": v["dtype"], "dims": v["dims"] or []}
            for v in self.vars(0) if v["persistable"] and v["kind"] not in NON_PARAMETER_KINDS
        ]  # fmt: skip
        return sorted(out, key=lambda entry: entry["name"])

    def version(self) -> Optional[Dict[str, Any]]:
        raw = (self._program.get("version") or {}).get("version")
        return None if raw is None else {"raw": raw, "text": version_text(raw)}

    def op_versions(self) -> Dict[str, int]:
        pairs = (self._program.get("op_version_map") or {}).get("pair") or []
        return {p.get("op_name"): (p.get("op_version") or {}).get("version", 0) for p in pairs}

    def op_compatible_map(self) -> Optional[Dict[str, Any]]:
        return None


class LiteTensor(pparse.Tensor):
    """One parameter; the bytes are read from the file when asked."""

    def __init__(self, record: Dict[str, Any], window: Any) -> None:
        self.name: str = record["name"]
        self.record = record
        self._window = window

    def get_type(self) -> str:
        return self.record["type"]

    def get_shape(self) -> List[int]:
        return list(self.record["shape"])

    def get_offsets(self) -> List[int]:
        return [self.record["offset"], self.record["offset"] + self.record["nbytes"]]

    def get_data_bytes(self) -> bytes:
        return self._window.read(self._window.start + self.record["offset"], self.record["nbytes"])

    def as_numpy(self) -> Any:
        if self.record["type"] not in NUMPY or self.record["problem"]:
            raise pparse.UnsupportedFormatException(f"no numpy view for {self.record['name']}: {self.record['problem'] or self.record['type']}")
        return numpy.frombuffer(self.get_data_bytes(), dtype=NUMPY[self.record["type"]]).reshape(self.record["shape"])


class PaddleLite(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.paddle_lite"
    RESULT_KEY = "paddle_lite"
    DEFAULT_NAME = "unnamed.nb"

    def _root(self) -> Dict[str, Any]:
        return self.root_node().value

    def header(self) -> Dict[str, Any]:
        skip = ("program", "params", "combined", "regions", "problems")
        return {key: value for key, value in self._root().items() if key not in skip}

    def program(self) -> LiteProgram:
        if not hasattr(self, "_program_cache"):
            node = self._root().get("program")
            self._program_cache = LiteProgram(fbs.to_plain(_table(node), node.ctx().parser().schema) if node is not None else {})
        return self._program_cache

    def graph(self) -> Dict[str, Any]:
        return self.program().graph()

    def metadata(self) -> Dict[str, Any]:
        root = self._root()
        return {
            "format": "paddle_lite", "form": root.get("form"), "meta_version": root.get("meta_version"),
            "opt_version": root.get("opt_version"), "program_version": self.program().version(),
            "op_versions": self.program().op_versions(),
        }  # fmt: skip

    def _param_nodes(self) -> List[Any]:
        root = self._root()
        if root.get("combined") is not None:
            combined = _table(root["combined"])
            return [(item, None) for item in (fbs.unwrap(combined.get("params")) or [])]
        return [(entry["desc"], entry) for entry in root.get("params", [])]

    def records(self) -> List[Dict[str, Any]]:
        """Per parameter: name, type, shape, ``offset``/``nbytes`` of its data (from the file start), the record."""
        if hasattr(self, "_records"):
            return self._records
        window = SourceWindow(self._extraction)
        out = []
        name_of: Dict[int, str] = {}
        for node, entry in self._param_nodes():
            table = _table(node) if entry is not None else fbs.unwrap(node)
            table = table if isinstance(table, dict) else {}
            var = fbs.unwrap(table.get("variable_type")) or {}  # the parser keeps a union's table under X_type
            if not name_of:
                schema = (node if entry is not None else self._root()["combined"]).ctx().parser().schema
                name_of = {int(v["value"]): v["name"] for e in schema.enums if e["name"].endswith("VarType_.Type") for v in e["values"]}
            code = fbs.unwrap(var.get("data_type"))
            kind = name_of.get(code if code is not None else 0, code)
            dtype, width = DTYPES.get(kind, (str(kind), None))
            shape = [int(d) for d in fbs.unwrap(var.get("dim")) or []]
            data = var.get("data")
            offset = nbytes = None
            if isinstance(data, pparse.Node):
                at = data.tell()  # absolute position of the vector's u32 length
                nbytes = int.from_bytes(window.read(at, 4), "little")
                offset = at + 4 - window.start
            count = 1
            for d in shape:
                count *= d
            problem = None
            if width is None:
                problem = f"no dtype for {kind}"
            elif nbytes is not None and count * width != nbytes:
                problem = f"{count} x {width} bytes != data length {nbytes}"
            out.append(
                dict(name=fbs.unwrap(table.get("name")) if isinstance(table, dict) else None, type=dtype, shape=shape,
                     offset=offset, nbytes=nbytes or 0, problem=problem,
                     record=None if entry is None else {k: entry[k] for k in ("offset", "total_size", "fb_offset")})
            )  # fmt: skip
        self._records = out
        return out

    def tensor_names(self) -> List[str]:
        return [r["name"] for r in self.records()]

    def tensor(self, name: str) -> LiteTensor:
        for record in self.records():
            if record["name"] == name:
                return LiteTensor(record, SourceWindow(self._extraction))
        raise KeyError(name)

    def tensors(self) -> List[LiteTensor]:
        window = SourceWindow(self._extraction)
        return [LiteTensor(r, window) for r in self.records()]

    def problems(self) -> List[str]:
        return list(self._root().get("problems", [])) + [f"{r['name']}: {r['problem']}" for r in self.records() if r["problem"]]

    # ----- regions -----
    def regions(self) -> List[Dict[str, Any]]:
        root = self._root()
        out: List[Dict[str, Any]] = [dict(region) for region in root.get("regions", [])]
        if root.get("form") != "flatbuffers":
            return sorted(out, key=lambda r: r["offset"])
        out.append(dict(kind="structure", name="header", offset=0, length=26, evidence="meta_version, opt_version, topo_size"))
        out.append(dict(kind="structure", name="topology", offset=root["topology_offset"], length=root["topo_size"], evidence="ProgramDesc FlatBuffer"))
        if "params_header_offset" in root:
            out.append(dict(kind="structure", name="params header", offset=root["params_header_offset"], length=root["params_header_size"], evidence="version, meta, count, max_tensor_size"))
        data = {r["record"]["offset"] if r["record"] else None: r for r in self.records()}
        for entry in root.get("params", []):
            record = data.get(entry["offset"])
            end = entry["offset"] + 4 + entry["total_size"]
            if record is not None and record["offset"] is not None and entry["offset"] < record["offset"] < end:
                out.append(dict(kind="structure", name=f"{record['name']} record", offset=entry["offset"], length=record["offset"] - entry["offset"], evidence="record sizes and ParamDesc"))
                out.append(dict(kind="data", name=record["name"], offset=record["offset"], length=record["nbytes"], evidence="ParamDesc.data"))
                tail = end - record["offset"] - record["nbytes"]
                if tail:
                    out.append(dict(kind="structure", name=f"{record['name']} record end", offset=record["offset"] + record["nbytes"], length=tail, evidence="ParamDesc"))
            else:
                out.append(dict(kind="structure", name="parameter record", offset=entry["offset"], length=4 + entry["total_size"], evidence="record sizes"))
        if root.get("combined") is not None:
            at, end = root["combined_offset"], self.size() or 0
            for record in sorted((r for r in self.records() if r["offset"] is not None), key=lambda r: r["offset"]):
                if not at <= record["offset"] <= record["offset"] + record["nbytes"] <= end:
                    continue
                if record["offset"] > at:
                    out.append(dict(kind="structure", name="combined params", offset=at, length=record["offset"] - at, evidence="CombinedParamsDesc FlatBuffer"))
                out.append(dict(kind="data", name=record["name"], offset=record["offset"], length=record["nbytes"], evidence="ParamDesc.data"))
                at = record["offset"] + record["nbytes"]
            if end > at:
                out.append(dict(kind="structure", name="combined params", offset=at, length=end - at, evidence="CombinedParamsDesc FlatBuffer"))
        return sorted(out, key=lambda r: r["offset"])

    def size(self) -> Optional[int]:
        window = SourceWindow(self._extraction)
        end = window.end()
        return None if end is None else end - window.start

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())

