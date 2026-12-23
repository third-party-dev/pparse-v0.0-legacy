"""MindSpore Lite models: tensors (inline or in the ``.msw``), graph with subgraphs, provenance and file map."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

# mindspore TypeId (type_id.h) -> (dtype name, bits)
DTYPES = {
    12: ("STRING", None), 30: ("BOOL", 8), 32: ("I8", 8), 33: ("I16", 16), 34: ("I32", 32), 35: ("I64", 64), 37: ("U8", 8),
    38: ("U16", 16), 39: ("U32", 32), 40: ("U64", 64), 42: ("F16", 16), 43: ("F32", 32), 44: ("F64", 64), 45: ("BF16", 16),
    48: ("C64", 64), 49: ("C128", 128), 50: ("I4", 4),
}  # fmt: skip
TENSOR_DATA_SLOT = 6  # Tensor.data
# MSL2 union slots whose meaning changed inside MSL2: tag -> (first and last release with the old name, the name, fields still fit).
REUSED_TAGS = {
    32: ((1, 2), (1, 4), "ControlDepend", False),
    89: ((1, 2), (1, 5), "MatMul", True),
    94: ((1, 2), (1, 5), "Merge", True),
    167: ((1, 2), (1, 4), "While", False),
    171: ((1, 2), (1, 4), "If", False),
    201: ((1, 3), (1, 4), "Attention", False),
    202: ((1, 4), (1, 4), "LSTMGrad", False),
    203: ((1, 4), (1, 4), "ScatterNdUpdate", False),
}
_VERSION = re.compile(r"(\d+)\.(\d+)")
WEIGHTS_HEAD = 4096


class Mslite(View):
    """Open the ``.ms``; ``weights`` (path or bytes of the ``.msw``) defaults to the file beside it."""

    PARSER_MODULE = "thirdparty.pparse.lazy.mslite"
    RESULT_KEY = "mslite"
    DEFAULT_NAME = "unnamed.ms"

    def __init__(self, weights: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._weights = weights

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        if self._weights is None and fpath.lower().endswith(".ms") and os.path.isfile(fpath + "w"):
            self._weights = fpath + "w"
        return super().open_fpath(fpath, recursion=recursion)

    # ----- tree access -----
    @property
    def format(self) -> Optional[str]:
        return self.root_node().value.get("format")

    def _model(self) -> Dict[str, Any]:
        model = self.root_node().value.get("model")
        return fbs.get(model, "root_table", {}) if model is not None else {}

    def _window(self) -> SourceWindow:
        return SourceWindow(self._extraction)

    def _schema(self) -> Any:
        return self.root_node().value["model"].ctx().parser().schema

    def _enum(self, name: str) -> Dict[int, str]:
        enum = next((e for e in self._schema().enums if e["name"].endswith("." + name)), {"values": []})
        return {int(value.get("value", 0)): value["name"] for value in enum["values"]}

    # ----- provenance -----
    def metadata(self) -> Dict[str, Any]:
        model = self._model()
        found: Dict[str, Any] = {"format": self.format}
        if not model:
            return found
        found.update(
            name=fbs.get(model, "name"), producer=fbs.get(model, "version"), framework_type=fbs.get(model, "fmkType", 0),
            mempool_size=fbs.get(model, "mempoolSize", 0), obfuscated=fbs.get(model, "obfuscate", False),
        )
        return found

    def release(self) -> Optional[Tuple[int, int]]:
        match = _VERSION.search(str(fbs.get(self._model(), "version", "")))
        return (int(match.group(1)), int(match.group(2))) if match else None

    # ----- tensors -----
    def tensors(self) -> List[Dict[str, Any]]:
        model = self._model()
        if not model:
            return []
        window, formats, compress = self._window(), self._enum("Format"), self._enum("WeightQuantCompressType")
        records = []
        for index, node in enumerate(fbs.get(model, "allTensors", [])):
            table = fbs.unwrap(node) or {}
            type_id = fbs.get(table, "dataType", 0)
            dtype, bits = DTYPES.get(type_id, (None, None))
            packing = compress.get(fbs.get(table, "weightQuantCompressType", 0), "NONE") if compress else "NONE"
            if fbs.get(table, "enableHuffmanCode", False):
                packing = "HUFFMAN"
            shape = list(fbs.get(table, "dims", ()))
            record: Dict[str, Any] = dict(
                index=index, name=fbs.get(table, "name"), type=dtype, type_id=type_id, shape=shape,
                layout=formats.get(fbs.get(table, "format", 0)), packing=packing, node_type=fbs.get(table, "nodeType", 0),
                offset=None, nbytes=None, data_file=None, errors=[],
            )
            quant = [
                {key: fbs.get(q, key, default) for key, default in (("scale", 1.0), ("zeroPoint", 0), ("numBits", 8))}
                for q in fbs.items(table, "quantParams")
            ]
            if quant:
                record["quantization"] = quant
            expected = self._expected(shape, bits) if packing == "NONE" else None
            external = fbs.items(table, "externalData")
            if external:
                place = external[0] or {}
                record.update(
                    data_file=fbs.get(place, "location"), offset=fbs.get(place, "offset", 0), nbytes=fbs.get(place, "length", -1),
                    checksum=fbs.get(place, "checkSum"),
                )
                if len(external) > 1:
                    record["errors"].append(f"{len(external)} external parts, only the first is described")
                if record["nbytes"] < 0:
                    record["nbytes"] = expected
            else:
                offset, length = fbs.vector_span(window, node, TENSOR_DATA_SLOT)
                if length:
                    record.update(offset=offset, nbytes=length)
            if record["nbytes"] and expected is not None and record["nbytes"] != expected:
                record["errors"].append(f"{record['nbytes']} bytes stored, {expected} expected")
            records.append(record)
        return records

    @staticmethod
    def _expected(shape: List[int], bits: Optional[int]) -> Optional[int]:
        if bits is None or any(dim < 0 for dim in shape):
            return None
        count = 1
        for dim in shape:
            count *= dim
        return (count * bits + 7) // 8

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        """The tensor's bytes; ``None`` when it has none, or the weight file is absent or too short."""
        offset, length = tensor["offset"], tensor["nbytes"]
        if offset is None or length is None or offset < 0 or length < 0:
            return None
        if tensor["data_file"] is None:
            window = self._window()
            data = window.read(window.start + offset, length)
        else:
            data = self._read_weights(offset, length)
        return data if len(data) == length else None

    def _read_weights(self, offset: int, length: int) -> bytes:
        # ``location`` comes from the file: it is reported, never opened as a path.
        if isinstance(self._weights, (bytes, bytearray)):
            return bytes(self._weights[offset : offset + length])
        if self._weights is None or offset + length > os.path.getsize(self._weights):
            return b""
        with open(self._weights, "rb") as handle:
            handle.seek(offset)
            return handle.read(length)

    # ----- graph -----
    def _operators(self) -> Iterator[Dict[str, Any]]:
        release = self.release()
        for index, table in enumerate(fbs.items(self._model(), "nodes")):
            table = table or {}
            value = (fbs.get(table, "primitive", {}) or {}).get("value_type")
            node = dict(
                index=index, name=fbs.get(table, "name"), op_type=None, attributes={},
                inputs=list(fbs.get(table, "inputIndex", ())), outputs=list(fbs.get(table, "outputIndex", ())),
                quant_type=fbs.get(table, "quantType", 0), device_type=fbs.get(table, "deviceType", -1),
            )
            if isinstance(value, pparse.Node):
                node["op_type"] = fbs.union_type(value)
                tag = next((t for t, name in self._enum("PrimitiveType").items() if name == node["op_type"]), None)
                old = REUSED_TAGS.get(tag) if self.format == "MSL2" and release else None
                if old and old[0] <= release <= old[1]:
                    node["op_type"], fits = old[2], old[3]
                else:
                    fits = True
                node["attributes"] = self._attributes(value) if fits else {}
                if not fits:
                    node["attributes_note"] = "table fields of this release are not in the shipped schema"
            elif value:
                node["op_type"] = f"primitive_{value}"
            yield node

    @staticmethod
    def _attributes(node: pparse.Node) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        stack = [(out, fbs.unwrap(node) or {})]
        while stack:
            target, table = stack.pop()
            for key, value in table.items():
                value = fbs.unwrap(value)
                if isinstance(value, dict):
                    target[key] = {}
                    stack.append((target[key], value))
                elif isinstance(value, list):
                    target[key] = []
                    for item in map(fbs.unwrap, value):
                        if isinstance(item, dict):
                            target[key].append({})
                            stack.append((target[key][-1], item))
                        else:
                            target[key].append(item)
                else:
                    target[key] = list(value) if isinstance(value, tuple) else value
        return out

    def graph(self) -> Dict[str, Any]:
        model = self._model()
        count = len(fbs.get(model, "allTensors", []))
        nodes = list(self._operators())
        inputs, outputs = list(fbs.get(model, "inputIndex", ())), list(fbs.get(model, "outputIndex", ()))
        errors = [f"graph {kind} {i} out of range" for kind, ids in (("input", inputs), ("output", outputs)) for i in ids if i >= count]
        producers: Dict[int, int] = {}
        for node in nodes:
            for tensor in node["outputs"]:
                if tensor >= count:
                    errors.append(f"node {node['index']}: output {tensor} out of range")
                producers.setdefault(tensor, node["index"])
        valued = {t["index"] for t in self.tensors() if t["nbytes"]}
        subgraphs = [
            dict(
                index=i, name=fbs.get(table, "name"), inputs=list(fbs.get(table, "inputIndices", ())),
                outputs=list(fbs.get(table, "outputIndices", ())), nodes=list(fbs.get(table, "nodeIndices", ())),
                tensors=list(fbs.get(table, "tensorIndices", ())),
            )
            for i, table in enumerate(fbs.items(model, "subGraph"))
        ]
        for sub in subgraphs:
            errors += [f"subgraph {sub['index']}: node {i} out of range" for i in sub["nodes"] if i >= len(nodes)]
            errors += [f"subgraph {sub['index']}: tensor {i} out of range" for key in ("inputs", "outputs", "tensors") for i in sub[key] if i >= count]
        known = set(inputs) | {i for sub in subgraphs for i in sub["inputs"]}
        edges = []
        for node in nodes:
            for tensor in node["inputs"]:
                if tensor >= count:
                    errors.append(f"node {node['index']}: input {tensor} out of range")
                elif tensor in producers:
                    edges.append(dict(producer=producers[tensor], tensor=tensor, consumer=node["index"]))
                elif tensor not in known and tensor not in valued:
                    errors.append(f"node {node['index']}: input {tensor} has no producer or data")
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, subgraphs=subgraphs, errors=errors)

    # ----- file map -----
    def regions(self) -> List[Dict[str, Any]]:
        """Every byte of the opened file, named."""
        window = self._window()
        end = window.end()
        size = None if end is None else end - window.start
        value = self.root_node().value
        if value.get("model") is not None:
            found, _problems = fbs.extents(window, self._schema())
            extra = [
                dict(kind="data", name=t["name"] or f"tensor[{t['index']}]", offset=t["offset"], length=t["nbytes"], evidence="E5")
                for t in self.tensors() if t["offset"] is not None and t["data_file"] is None
            ]
            return fbs.file_map(window, found, extra)
        regions = [dict(region) for region in value.get("regions", [])]
        if value.get("format") == "encrypted":
            regions += [
                dict(kind="structure", name=f"chunk[{i}] header", offset=c["offset"], length=c["cipher_offset"] - c["offset"], evidence="E4")
                for i, c in enumerate(value["chunks"])
            ]
        elif regions:
            regions.append(dict(kind="structure", name="magic", offset=0, length=4, evidence="E5"))
            regions[1]["length"] = None if size is None else size - WEIGHTS_HEAD
        return sorted(regions, key=lambda region: region["offset"])

    def missing(self) -> List[Dict[str, Any]]:
        """Weight files that tensors refer to and that are not at hand."""
        names = sorted({t["data_file"] for t in self.tensors() if t["data_file"] is not None})
        return [] if self._weights is not None else [dict(kind="missing", name=name, offset=0, length=None, evidence="Tensor.externalData") for name in names]

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
