#!/usr/bin/env python3
"""MNN models: tensors, graph and metadata over the schema-driven FlatBuffers parse.

Weights live in the parameters of operators (``Const`` blobs, convolution vectors) and may be moved to a
sidecar ``<model>.mnn.weight``, addressed by ``external`` offsets. See docs/formats/FORMAT-mnn.md.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import get, items, root_table, union_type, unwrap

log = logging.getLogger(__name__)

# MNN.DataType -> (dtype name, element bytes)
_DTYPES = {
    1: ("F32", 4), 2: ("F64", 8), 3: ("I32", 4), 4: ("U8", 1), 5: ("I16", 2), 6: ("I8", 1), 9: ("I64", 8),
    10: ("BOOL", 1), 11: ("I8", 1), 12: ("U8", 1), 13: ("I32", 4), 14: ("BF16", 2), 15: ("I16", 2), 16: ("U16", 2),
    17: ("U16", 2), 19: ("F16", 2),
}
# IDSTQuan.type values whose buffer is the plain element array.
_QUANT_BUFFERS = {3: ("F16", 2), 4: ("I8", 1)}
# Blob field -> element bytes
_VECTORS = {"float32s": 4, "int32s": 4, "int64s": 8, "int8s": 1, "uint8s": 1}
_PAYLOAD = ("weight", "bias", "buffer", "alpha", "external", "quanParameter", "symmetricQuan", *_VECTORS)
MAX_DIMS = 16


@lru_cache(maxsize=1)
def _enums() -> Dict[str, Dict[int, str]]:
    schema = json.loads(resources.files("thirdparty.pparse.data").joinpath("fbs/mnn/MNN.json").read_text())
    return {
        enum["name"].split(".")[-1]: {value.get("value", 0): value["name"] for value in enum["values"]}
        for enum in schema["enums"]
    }


def _enum(name: str, value: Any) -> Any:
    return _enums()[name].get(value, value)


def _ints(table: Any, key: str) -> list:
    return [unwrap(item) for item in get(table, key, [])]


def _text(value: Any) -> Any:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def _plain(value: Any, depth: int = 0) -> Any:
    """A parameter value without nodes; long vectors are summarized."""
    value = unwrap(value)
    if isinstance(value, dict):
        if depth >= 3:
            return "..."
        return {key: _plain(child, depth + 1) for key, child in value.items() if key not in _PAYLOAD}
    if isinstance(value, (list, tuple)):
        return [_plain(child, depth + 1) for child in value] if len(value) <= 64 else f"<{len(value)} values>"
    return _text(value)


class MNN(View):
    """MNN models (flatbuffers with the MNN schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.mnn"

    _path: Optional[str] = None

    def open_fpath(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None) -> "MNN":
        self._path = str(fpath)
        return super().open_fpath(fpath, recursion=recursion)

    def parser_options(self, fname: str) -> dict:
        return {
            "ext_list": [Path(fname).suffix],
            "pkg_namespace": "thirdparty.pparse.data",
            "relative_path": "fbs/mnn/MNN.json",
        }

    # -- parse tree access -------------------------------------------------

    def _net(self) -> dict:
        return root_table(self)

    def _graphs(self):
        """``(subgraph name or None, tensor names, ops, descriptions)``; the main graph comes first."""
        net = self._net()
        yield None, items(net, "tensorName"), items(net, "oplists"), items(net, "extraTensorDescribe")
        for sub in items(net, "subgraphs"):
            yield get(sub, "name", ""), items(sub, "tensors"), items(sub, "nodes"), items(sub, "extraTensorDescribe")

    def _span(self, node: Any, width: int) -> Optional[tuple]:
        """``(offset in the file, byte length)`` of a vector field's elements."""
        if not isinstance(node, pparse.Node):
            return None
        window = SourceWindow(self._extraction)
        head = window.read(node.tell(), 4)
        if len(head) != 4:
            return None
        return node.tell() - window.start + 4, int.from_bytes(head, "little") * width

    def _bytes(self, offset: int, length: int) -> Optional[bytes]:
        window = SourceWindow(self._extraction)
        data = window.read(window.start + offset, length)
        return data if len(data) == length else None

    def _sidecar(self) -> Optional[Path]:
        """``<model>.mnn.weight`` beside the model; the path stored in the file is never followed."""
        if self._path is None:
            return None
        path = Path(self._path + ".weight")
        return path if path.is_file() else None

    def _external(self, record: dict, offset: int, length: int) -> dict:
        record.update(offset=offset, nbytes=length, data_file="<model>.mnn.weight", data=None, missing=True)
        path = self._sidecar()
        if path is not None and 0 <= offset and 0 <= length and offset + length <= path.stat().st_size:
            with path.open("rb") as stream:
                stream.seek(offset)
                record.update(data=stream.read(length), missing=False)
        return record

    # -- tensors -----------------------------------------------------------

    def _vector(self, name: str, dtype: Optional[tuple], shape: list, node: Any, width: int) -> dict:
        record = dict(name=name, type=dtype[0] if dtype else None, shape=shape, offset=None, nbytes=None, data=None)
        span = self._span(node, width)
        if span:
            record.update(offset=span[0], nbytes=span[1], data=self._bytes(*span))
        return record

    def _const(self, name: str, blob: dict) -> dict:
        kind = get(blob, "dataType", 1)
        dtype = _DTYPES.get(kind)
        shape = _ints(blob, "dims")
        external = _ints(blob, "external")
        field = next((key for key in _VECTORS if blob.get(key) is not None), None)
        record = self._vector(name, dtype, shape, blob.get(field) if field else None, _VECTORS.get(field, 1))
        record["data_format"] = _enum("MNN_DATA_FORMAT", get(blob, "dataFormat", 0))
        if not field and len(external) >= 2:
            self._external(record, external[0], external[1])
        count = 1
        for dim in shape[:MAX_DIMS]:
            count *= max(dim, 0)
        if dtype and record["nbytes"] is not None and record["nbytes"] != count * dtype[1]:
            record["size_mismatch"] = count * dtype[1]
        return record

    def _weights(self, name: str, kind: str, params: dict) -> List[dict]:
        """Constant vectors of an operator's parameter table."""
        found = []
        common = get(params, "common")
        out, inputs = get(common, "outputCount", 0), get(common, "inputCount", 0)
        group = get(common, "group", 1) or 1
        kernel = [get(common, "kernelY", 1), get(common, "kernelX", 1)]
        if kind == "Convolution2D":
            shape = [out, inputs // group] + kernel
        elif kind == "InnerProduct":
            shape = [get(params, "outputCount", 0), None]
        else:
            shape = None
        for field, width, dtype in (("weight", 4, "F32"), ("bias", 4, "F32")):
            node = params.get(field)
            span = self._span(node, width)
            if not span or not span[1]:
                continue
            count = span[1] // width
            dims = [count]
            if field == "weight" and shape:
                if shape[1] is None and shape[0] > 0 and count % shape[0] == 0:
                    dims = [shape[0], count // shape[0]]
                elif None not in shape and count == shape[0] * shape[1] * shape[2] * shape[3]:
                    dims = shape
            found.append(self._vector(f"{name}.{field}", (dtype, width), dims, node, width))
        quant = get(params, "quanParameter")
        if quant and quant.get("buffer") is not None:
            encoding = get(quant, "type", 1)
            plain = _QUANT_BUFFERS.get(encoding)
            record = self._vector(f"{name}.weight", plain, shape if plain and shape and None not in shape else [],
                                  quant.get("buffer"), 1)
            record["quantization"] = dict(
                encoding={1: "codebook", 2: "sparse codebook", 3: "fp16", 4: "int8"}.get(encoding, encoding),
                scales=_plain(quant.get("alpha")),
            )
            found.append(record)
        symmetric = get(params, "symmetricQuan")
        if symmetric:
            for field, width, dtype in (("weight", 1, "I8"), ("bias", 4, "I32")):
                span = self._span(symmetric.get(field), width)
                if not span or not span[1]:
                    continue
                count = span[1] // width
                full = field == "weight" and shape and None not in shape and count == shape[0] * shape[1] * shape[2] * shape[3]
                record = self._vector(f"{name}.{field}", (dtype, width), shape if full else [count], symmetric.get(field), width)
                record["quantization"] = dict(scales=_plain(symmetric.get("scale")))
                found.append(record)
        external = _ints(params, "external")
        if kind == "Convolution2D" and len(external) >= 3:
            offset, weight_bytes, second = external[:3]
            found.append(self._external(dict(name=f"{name}.weight", type=None, shape=shape), offset, weight_bytes))
            if second:
                label = "alpha" if quant else "bias"
                found.append(self._external(dict(name=f"{name}.{label}", type=None, shape=[]), offset + weight_bytes, second))
        return found

    def _op_tensors(self, op: dict, names: list) -> List[dict]:
        node = op.get("main_type")
        params = unwrap(node)
        if not isinstance(params, dict):
            return []
        kind = union_type(node)
        if _enum("OpType", get(op, "type", 0)) == "Const" and kind == "Blob":
            outputs = _ints(op, "outputIndexes")
            name = names[outputs[0]] if outputs and 0 <= outputs[0] < len(names) else get(op, "name", "")
            return [self._const(_text(name), params)]
        return self._weights(_text(get(op, "name", "")), kind, params)

    def tensors(self) -> List[Dict[str, Any]]:
        """Constants and operator weights. ``offset`` is in the model, or in ``data_file`` when that is set."""
        found = []
        for subgraph, names, ops, _ in self._graphs():
            for op in ops:
                for record in self._op_tensors(op, names):
                    if subgraph is not None:
                        record["subgraph"] = subgraph
                    found.append(record)
        return found

    # -- graph and metadata ------------------------------------------------

    def graph(self) -> Dict[str, Any]:
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        for subgraph, names, ops, described in self._graphs():
            producer: Dict[int, int] = {}
            consumed = set()
            first = len(nodes)
            shapes = {get(d, "index"): _ints(get(d, "blob"), "dims") for d in described if get(d, "blob") is not None}

            def name(index: int) -> str:
                if not 0 <= index < len(names):
                    errors.append(f"tensor index {index} is out of range")
                    return f"#{index}"
                return _text(names[index])

            for op in ops:
                index = len(nodes)
                produced = _ints(op, "outputIndexes")
                for tensor in produced:
                    producer.setdefault(tensor, index)
                node = dict(
                    index=index, name=_text(get(op, "name", "")), op_type=_enum("OpType", get(op, "type", 0)),
                    inputs=[name(i) for i in _ints(op, "inputIndexes")], outputs=[name(i) for i in produced],
                    attributes=_plain(op.get("main_type")) if isinstance(unwrap(op.get("main_type")), dict) else {},
                )
                if any(i in shapes for i in produced):
                    node["output_shapes"] = [shapes.get(i) for i in produced]
                if subgraph is not None:
                    node["subgraph"] = subgraph
                nodes.append(node)
                if node["op_type"] == "Input" and subgraph is None:
                    inputs += node["outputs"]
            for position, op in enumerate(ops):
                for tensor in _ints(op, "inputIndexes"):
                    consumed.add(tensor)
                    if tensor in producer:
                        edges.append(dict(producer=producer[tensor], tensor=name(tensor), consumer=first + position))
            if subgraph is None:
                declared = [_text(n) for n in items(self._net(), "outputName")]
                outputs = declared or [name(i) for i in producer if i not in consumed]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)

    def metadata(self) -> Dict[str, Any]:
        net = self._net()
        extra = get(net, "extraInfo")
        biz = _text(get(net, "bizCode"))
        found = dict(
            uuid=_text(get(net, "mnn_uuid")), biz_code=biz, converter_version=_text(get(extra, "version")),
            source=_enum("NetSource", get(net, "sourceType", 0)), usage=_enum("Usage", get(net, "usage", 0)),
            forward_type=_enum("ForwardType", get(net, "preferForwardType", 0)),
            operators=len(items(net, "oplists")), subgraphs=[_text(get(s, "name")) for s in items(net, "subgraphs")],
        )
        if isinstance(biz, str) and biz.startswith("{"):
            try:
                found["biz_metadata"] = json.loads(biz)
            except ValueError:
                pass
        return found

    def regions(self) -> List[Dict[str, Any]]:
        span = self._span((get(self._net(), "extraInfo") or {}).get("buffer"), 1)
        if not span or not span[1]:
            return []
        return [dict(kind="embedded", name="ExtraInfo.buffer", offset=span[0], length=span[1],
                     evidence="writeFb.cpp: a nested MNN.Extra FlatBuffer")]
