"""Samsung .nnc view: tensors, graph, provenance and region map (docs/formats/FORMAT-nnc.md).

The ENNC FlatBuffer is a TFLite fork, so tensors, operators and subgraphs reuse the shapes of
``view/tflite.py``. Names come from the bundled ENNC schema (``data/fbs/ennc/schema.json``).
"""

from __future__ import annotations

import io
import json
import math
from importlib import resources
from typing import Any, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.nnc import MODULE, meta
from thirdparty.pparse.lazy.nnc.state import inline_location
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import tflite
from thirdparty.pparse.view.base import View

NO_PRODUCER = 0xFFFFFFFF
# ENN_NPU options that are hex text of unknown ciphertext when "Encripted" (their spelling) is true.
ENCRYPTED_OPTIONS = ("COMPILED_COMMAND", "NAME")


class _Schema:
    """Enum names of the ENNC schema (loaded once)."""

    _cache: Optional["_Schema"] = None

    def __init__(self) -> None:
        options = meta.SCHEMA_OPTIONS
        with (resources.files(options["pkg_namespace"]) / options["relative_path"]).open("r") as fobj:
            raw = json.load(fobj)
        self.by_index = [{int(v.get("value", 0)): v["name"] for v in e["values"]} for e in raw["enums"]]
        self.enums = {e["name"]: names for e, names in zip(raw["enums"], self.by_index)}

    @classmethod
    def get(cls) -> "_Schema":
        if cls._cache is None:
            cls._cache = cls()
        return cls._cache


_get = tflite._get


def _table(value: Any) -> dict:
    return value.value if isinstance(value, pparse.Node) else value


class Tensor(tflite.Tensor):
    """``SubGraph.tensors`` entry with its ``Buffer``, plus the Samsung producer and consumer fields."""

    @property
    def producer(self) -> Optional[int]:
        value = _get(self._entry, "producer", NO_PRODUCER)
        return None if value == NO_PRODUCER else value

    @property
    def consumers(self) -> list[int]:
        return list(_get(self._entry, "consumers", ()) or ())

    @property
    def binding(self) -> int:
        return int(_get(self._entry, "binding", 0))

    @property
    def type_name(self) -> str:
        return _Schema.get().enums["tflite.TensorType"].get(self.type_id, f"TYPE_{self.type_id}")

    def data_ref(self) -> dict:
        """``kind``: ``inline`` (``Buffer.data``), ``offset`` (``Buffer.offset/size``), ``none``."""
        buf = self._buffer
        if buf is not None:
            offset, size = _get(buf, "offset", 0), _get(buf, "size", 0)
            if size:
                # Relative to the start of the FlatBuffer.
                return {"kind": "offset", "offset": self._model.flatbuffer_offset() + offset, "length": size}
            if "data" in buf:
                offset, length = inline_location(self._model._source(), self._buffer_node)
                return {"kind": "inline", "offset": offset, "length": length}
        return {"kind": "none", "offset": None, "length": 0}

    def get_data_bytes(self) -> bytes:
        ref = self.data_ref()
        if ref["kind"] == "none":
            return b""
        return self._model.read_range(ref["offset"], ref["length"])

    def as_dict(self) -> dict:
        ref, nbytes = self.data_ref(), self.nbytes
        return {
            "index": self.index,
            "name": self.name,
            "type": self.type_name,
            "dtype": tflite.TENSOR_TYPES.get(self.type_name, (None, None))[0],
            "shape": self.get_shape(),
            "buffer": self.buffer_index,
            "elem_count": self.elem_count,
            "nbytes": nbytes,
            "data": ref,
            # PoseNet stores one byte more than its shape; both values are kept.
            "length_mismatch": ref["kind"] != "none" and nbytes is not None and ref["length"] != nbytes,
            "producer": self.producer,
            "consumers": self.consumers,
            "binding": self.binding,
        }


class OperatorCode(tflite.OperatorCode):
    def __init__(self, table: dict) -> None:
        super().__init__(table)
        names = _Schema.get().enums["tflite.BuiltinOperator"]
        self.builtin_name = names.get(self.builtin_code, f"OP_{self.builtin_code}")


class Operator(tflite.Operator):
    def __init__(self, index: int, table: dict, codes: list) -> None:
        super().__init__(index, table, codes)
        self.target_hw = int(_get(table, "target_hw", 0))

    @staticmethod
    def _decode_options(node: pparse.Node) -> dict[str, Any]:
        """Option table as plain values; byte vectors stay out, enum fields become names."""
        fields = {f["name"]: f for f in node.ctx().type_desc().get("fields", [])}
        enums = _Schema.get().by_index
        out: dict[str, Any] = {}
        for name, value in node.value.items():
            info = fields.get(name, {}).get("type", {})
            if info.get("base_type", "").lower() == "vector":
                continue
            value = tflite._plain(value)
            if info.get("base_type", "").lower() in ("byte", "ubyte", "int", "uint") and "index" in info:
                value = enums[info["index"]].get(value, value)
            out[name] = value
        return out

    def as_dict(self) -> dict:
        return {**super().as_dict(), "target_hw": self.target_hw}


class SubGraph(tflite.SubGraph):
    def __init__(self, index: int, table: dict, model: "NNC") -> None:
        self.index = index
        self._table = table
        self.name = _get(table, "name")
        self.inputs = list(_get(table, "inputs", ()) or ())
        self.outputs = list(_get(table, "outputs", ()) or ())
        buffers = model._buffers()
        self.tensors = []
        for i, item in enumerate(_get(table, "tensors", ()) or ()):
            entry = _table(item)
            b = int(_get(entry, "buffer", 0))
            node = buffers[b] if 0 < b < len(buffers) else None
            self.tensors.append(Tensor(entry, node.value if node else None, model, i, node))
        codes = model.operator_codes()
        self.operators = [Operator(i, _table(op), codes) for i, op in enumerate(_get(table, "operators", ()) or ())]


class NNC(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "nnc"
    DEFAULT_NAME = "unnamed.nnc"

    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._window: Optional[SourceWindow] = None
        self._subgraphs: Optional[list[SubGraph]] = None

    def _after_load(self) -> None:
        self._window = None
        self._subgraphs = None

    # ----- tree access -----
    def _value(self) -> dict:
        return self.root_node().value

    def _model(self) -> dict:
        return self._value()["model"].value["root_table"].value

    def _buffers(self) -> list[pparse.Node]:
        return list(_get(self._model(), "buffers", ()) or ())

    def _source(self) -> SourceWindow:
        if self._window is None:
            self._window = SourceWindow(self._extraction)
        return self._window

    def read_range(self, offset: int, length: int) -> bytes:
        """``length`` bytes at an extraction-relative ``offset``."""
        win = self._source()
        end = win.end()
        if end is not None and win.start + offset + length > end:
            raise pparse.EndOfDataException(f"data {offset}+{length} lies outside the file")
        data = win.read(win.start + offset, length)
        if len(data) != length:
            raise pparse.EndOfDataException(f"data {offset}+{length} is cut short")
        return data

    def flatbuffer_offset(self) -> int:
        return self._value()["flatbuffer"]["offset"]

    # ----- public API -----
    @property
    def version(self) -> int:
        return int(_get(self._model(), "version", 0))

    @property
    def wrapper_version(self) -> Optional[int]:
        return self._value()["wrapper_version"]

    def operator_codes(self) -> list[OperatorCode]:
        return [OperatorCode(_table(c)) for c in _get(self._model(), "operator_codes", ()) or ()]

    def subgraphs(self) -> list[SubGraph]:
        if self._subgraphs is None:
            self._subgraphs = [
                SubGraph(i, _table(s), self) for i, s in enumerate(_get(self._model(), "subgraphs", ()) or ())
            ]
        return self._subgraphs

    def tensor_names(self) -> list[str]:
        return [t.name for sg in self.subgraphs() for t in sg.tensors]

    def tensor(self, name: str) -> Tensor:
        for sg in self.subgraphs():
            for t in sg.tensors:
                if t.name == name:
                    return t
        raise KeyError(name)

    def ncp(self) -> Optional[dict]:
        return self._value()["ncp"]

    def problems(self) -> list[str]:
        return self._value()["problems"]

    def regions(self) -> list[dict]:
        return self._value()["regions"]

    def coverage(self) -> dict:
        by_kind: dict[str, int] = {}
        for r in self.regions():
            by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + r["length"]
        total = sum(by_kind.values())
        named = total - by_kind.get("padding", 0)
        return {"total": total, "by_kind": by_kind, "fraction": named / total if total else 0.0}

    def signature_keys(self) -> list[str]:
        return [_get(_table(s), "signature_key") for s in _get(self._model(), "signature_defs", ()) or ()]

    def npu_options(self) -> Optional[dict]:
        """The ENN_NPU options: binary name and the decoded FlexBuffer map."""
        for sg in self.subgraphs():
            for op in sg.operators:
                if op.options_type != "EnnNpuOptions":
                    continue
                table = next(
                    node for key, node in op._table.items() if key == "builtin_options_type"
                )
                raw = _get(table.value, "info")
                info = _flexbuffer(bytes(raw)) if raw is not None else {}
                encrypted = str(info.get("Encripted", "")).lower() == "true"
                return {
                    "binary_name": op.options.get("binary_name"),
                    "info": info,
                    "encrypted": [k for k in ENCRYPTED_OPTIONS if encrypted and k in info],
                }
        return None

    def metadata(self) -> dict:
        ncp = self.ncp()
        header = (ncp or {}).get("header", {})
        options = self.npu_options()
        return {
            "container": self._value()["container"],
            "wrapper_version": self.wrapper_version,
            "version": self.version,
            "description": _get(self._model(), "description"),
            "signature_keys": self.signature_keys(),
            "graph_names": [sg.name for sg in self.subgraphs()],
            "ncp_version": header.get("hdr_version"),
            "ncp_model_name": header.get("model_name"),
            "ncp_build": header.get("build", []),
            "npu": options,
        }

    def graph(self) -> dict:
        return {"format": "nnc", "version": self.version, "subgraphs": [sg.graph() for sg in self.subgraphs()]}

    def check_graph(self) -> list[str]:
        """Index bounds, producers, and agreement of producer, consumers and binding with the operator lists."""
        problems: list[str] = []
        for sg in self.subgraphs():
            n = len(sg.tensors)
            produced: dict[int, int] = {}
            consumed: dict[int, list[int]] = {}
            refs = [("graph input", t) for t in sg.inputs] + [("graph output", t) for t in sg.outputs]
            for op in sg.operators:
                if op.code is None:
                    problems.append(f"op {op.index}: opcode_index {op.opcode_index} out of range")
                refs += [(f"op {op.index}", t) for t in op.inputs + op.outputs]
                for t in op.outputs:
                    produced[t] = op.index
                for t in op.inputs:
                    consumed.setdefault(t, []).append(op.index)
            problems += [f"{where}: tensor {t} out of range" for where, t in refs if not 0 <= t < n]
            for t in sg.tensors:
                has_data = t.data_ref()["kind"] != "none"
                if t.index in consumed and t.index not in produced and t.index not in sg.inputs and not has_data:
                    problems.append(f"tensor {t.index} is consumed but never produced")
                if t.producer != produced.get(t.index):
                    problems.append(f"tensor {t.index}: producer field disagrees with the operators")
                # Constants list no consumers although ENN_NPU reads them.
                if not has_data and t.consumers != consumed.get(t.index, []):
                    problems.append(f"tensor {t.index}: consumers field disagrees with the operators")
            io_order = sg.inputs + sg.outputs
            bound = [t for t in sg.tensors if t.binding]
            for t in bound:
                position = io_order.index(t.index) + 1 if t.index in io_order else 0
                if t.binding >> 24 != position:
                    problems.append(f"tensor {t.index}: binding names I/O position {t.binding >> 24}, not {position}")
                if t.binding & 0xFFFF00 or t.data_ref()["kind"] != "none":
                    problems.append(f"tensor {t.index}: unexpected binding {t.binding:#x}")
            # Byte 0 numbers the tensors that are not constants, 1 to N.
            variables = sum(t.data_ref()["kind"] == "none" for t in sg.tensors)
            if bound and sorted(t.binding & 0xFF for t in bound) != list(range(1, variables + 1)):
                problems.append(f"subgraph {sg.index}: binding order is not 1 to {variables}")
            for op in sg.operators:
                if op.options_type != "CastOptions" or not all(0 <= t < n for t in op.inputs[:1] + op.outputs[:1]):
                    continue
                for key, ids in (("in_data_type", op.inputs), ("out_data_type", op.outputs)):
                    # An absent enum field is its default, FLOAT32.
                    if ids and op.options.get(key, "FLOAT32") != sg.tensors[ids[0]].type_name:
                        problems.append(f"op {op.index}: {key} disagrees with tensor {ids[0]}")
        return problems


def _flexbuffer(data: bytes) -> dict:
    """A FlexBuffers map as plain values; ``{}`` when it does not parse."""
    try:
        extraction = pparse.BytesExtraction(name="info.flexbuffers", reader=pparse.BytesIoData(io.BytesIO(data)).open())
        factory = pparse.default_registry().parser("thirdparty.pparse.lazy.flexbuffers")
        root = factory()(extraction, "flexbuffers").new_result_root().load()
        value = tflite._plain(root.value["value"])
    except (pparse.UnsupportedFormatException, pparse.EndOfDataException, KeyError):
        return {}
    return value if isinstance(value, dict) else {}
