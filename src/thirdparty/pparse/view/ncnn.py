"""ncnn and PNNX: the layer graph, and the tensors its companion weights file holds."""

from __future__ import annotations

import io
import os
import struct
import zipfile
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import meta
from thirdparty.pparse.lazy.ncnn.layers import PARAMS
from thirdparty.pparse.lib.container import GroupExtraction
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

SHAPE_HINT, FEATURE_MASK = "30", "31"  # parameters every layer accepts (net.cpp)


def _word_as_float(value: Any) -> Any:
    return struct.unpack("<f", struct.pack("<i", value))[0] if isinstance(value, int) else value


def attributes(layer: Dict[str, Any], binary: bool) -> Dict[str, Any]:
    """Named parameters. A binary graph stores raw words, so the documented type decides which are floats."""
    table = PARAMS.get(layer["type"], {})
    found = {}
    for key, value in layer["params"].items():
        if key in (SHAPE_HINT, FEATURE_MASK) and key.isdigit() and int(key) not in table:
            name, kind = ("top_shapes", "a") if key == SHAPE_HINT else ("feature_mask", "i")
        else:
            name, kind = table.get(int(key), (key, None)) if key.isdigit() else (key, None)
        if binary and kind == "f":
            value = _word_as_float(value)
        found[name] = value
    return found


def shape_hints(layer: Dict[str, Any]) -> Dict[str, List[int]]:
    """Parameter 30: ``rank, w, h, (d,) c`` per output, padded to one width. Returned outermost dimension first."""
    hint, outputs = layer["params"].get(SHAPE_HINT), layer["outputs"]
    if not isinstance(hint, list) or not outputs or len(hint) % len(outputs):
        return {}
    step = len(hint) // len(outputs)
    if step not in (4, 5) or not all(isinstance(item, int) for item in hint):
        return {}
    shapes = {}
    for position, blob in enumerate(outputs):
        rank, *dims = hint[position * step : (position + 1) * step]
        if 1 <= rank <= 4 and rank < step:
            # The channel count is always the last word (net.cpp load_shape_hints).
            used = dims[: rank - 1] + [dims[-1]] if rank >= 3 else dims[:rank]
            shapes[blob] = used[::-1]
    return shapes


class NcnnWeights(View):
    """A ``.bin``; the layout comes from ``param`` (a path) or the graph file of the same stem."""

    PARSER_MODULE = "thirdparty.pparse.lazy.ncnn.weights"
    RESULT_KEY = "ncnn_weights"
    DEFAULT_NAME = "unnamed.bin"

    def __init__(self, param: Optional[str] = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self.param = param

    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {"param": self.param} if self.param else {}

    def tensors(self) -> List[Dict[str, Any]]:
        return [dict(record) for record in self.root_node()._value.get("tensors", [])]

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node()._value.get("regions", [])]

    def status(self) -> Dict[str, Any]:
        """Whether the layout covers the file, and what stopped it when it does not."""
        value = self.root_node()._value
        left = sum(r["length"] or 0 for r in value.get("regions", []) if r["kind"] == "opaque")
        return dict(
            graph_source=value.get("graph_source"), tensors=len(value.get("tensors", [])), unaccounted_bytes=left,
            custom_layers=list(value.get("custom_layers", [])), unsupported=value.get("unsupported"),
        )

    def values(self, record: Dict[str, Any]) -> Any:
        """The tensor as a NumPy array; ``BF16`` and lookup-table tensors are widened to float32."""
        import numpy

        raw, shape = record["data"].value, record["shape"]
        if record["type"] == "BF16":
            wide = numpy.frombuffer(raw, "<u2").astype("<u4") << 16
            return wide.view("<f4").reshape(shape)
        if "table_offset" in record:
            window = SourceWindow(self._extraction)
            table = numpy.frombuffer(window.read(window.start + record["table_offset"], meta.PALETTE_BYTES), "<f4")
            return table[numpy.frombuffer(raw, "u1")].reshape(shape)
        kind = {"F32": "<f4", "F16": "<f2", "I8": "i1"}.get(record["type"])
        if kind is None:
            raise ValueError(f"{record['name']}: bit-packed {record['type']} rows are not unpacked")
        return numpy.frombuffer(raw, kind).reshape(shape)


class Ncnn(View):
    """Open the graph; ``weights`` (path or bytes) defaults to the companion beside a file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.ncnn"
    RESULT_KEY = "ncnn"
    DEFAULT_NAME = "unnamed.param"

    def __init__(self, weights: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._source = weights
        self._weights: Optional[NcnnWeights] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        if self._source is None:
            for suffix, other in ((".param.bin", ".bin"), (".param", ".bin"), (".cfg.ncnn", ".weights.ncnn")):
                if str(fpath).lower().endswith(suffix):
                    candidate = str(fpath)[: -len(suffix)] + other
                    self._source = candidate if os.path.isfile(candidate) else None
                    break
        return super().open_fpath(fpath, recursion=recursion)

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def layers(self) -> List[Dict[str, Any]]:
        return self._value().get("layers", [])

    def weights(self) -> Optional[NcnnWeights]:
        """The companion parsed with this graph; ``None`` when absent (or a PNNX archive)."""
        if self._weights is None and self._source is not None and self._value().get("dialect") == "ncnn":
            view = NcnnWeights(tolerant=self.tolerant)
            if isinstance(self._source, (bytes, bytearray)):
                data: Any = pparse.BytesIoData(bytes_io=io.BytesIO(bytes(self._source)))
                name = "weights.bin"
            else:
                data, name = pparse.FileData(path=self._source), str(self._source)
            anchor = pparse.BytesExtraction(name=name, reader=pparse.Range.open_ended(data.open()))
            view._extraction = GroupExtraction(anchor, {"param": self._extraction})
            try:
                factory = pparse.default_registry().parser(view.PARSER_MODULE)
                factory()(view._extraction, view.RESULT_KEY).new_result_root().load()
            except pparse.EndOfDataException as error:
                view._record(error)
            except pparse.UnsupportedFormatException as error:
                view._record(error)
                if not self.tolerant:
                    raise
            self._weights = view
        return self._weights

    def tensors(self) -> List[Dict[str, Any]]:
        """Tensor records. Without a weights file only PNNX graphs, which spell out dtype and shape, have any."""
        if self._value().get("dialect") == "pnnx":
            return self._pnnx_tensors()
        weights = self.weights()
        return weights.tensors() if weights is not None else []

    def _pnnx_tensors(self) -> List[Dict[str, Any]]:
        records = []
        for layer in self.layers():
            for key, signature in layer["params"].items():
                if key[:1] == "@":
                    dtype, shape = meta.pnnx_type(str(signature))
                    records.append(
                        dict(name=f"{layer['name']}.{key[1:]}", layer=layer["index"], type=dtype, shape=shape, data_file="bin")
                    )
        return records

    def pnnx_data(self, name: str) -> Optional[bytes]:
        """A PNNX tensor's bytes: the stored member ``<operator>.<attribute>`` of the ``.pnnx.bin`` archive."""
        if self._source is None:
            return None
        source = io.BytesIO(self._source) if isinstance(self._source, (bytes, bytearray)) else self._source
        with zipfile.ZipFile(source) as archive:
            try:
                info = archive.getinfo(name)
            except KeyError:
                return None
            if info.compress_type != zipfile.ZIP_STORED:  # PNNX never compresses: do not inflate a surprise
                raise pparse.UnsupportedFormatException(f"{name} is compressed")
            return archive.read(info)

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        known = set(meta.LAYER_TYPES)
        custom = sorted({layer["type"] for layer in self.layers() if layer["type"] not in known})
        return dict(
            encoding=value.get("encoding"), dialect=value.get("dialect"), layer_count=value.get("layer_count"),
            blob_count=value.get("blob_count"), custom_types=[] if value.get("dialect") == "pnnx" else custom,
        )

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self._value().get("regions", [])]

    def graph(self) -> Dict[str, Any]:
        """Blobs link layers; a blob nobody consumes is an output (ncnn stores no output list)."""
        value = self._value()
        binary, pnnx = value.get("encoding") == "binary", value.get("dialect") == "pnnx"
        plans: Dict[int, List[str]] = {}
        if pnnx:
            for record in self._pnnx_tensors():
                plans.setdefault(record["layer"], []).append(record["name"])
        nodes, edges, errors = [], [], []
        inputs: List[str] = []
        shapes: Dict[str, Any] = {}
        producer: Dict[str, int] = {}
        consumed = set()
        for layer in self.layers():
            index = layer["index"]
            if not pnnx:
                try:
                    plan = meta.weight_plan(layer["type"], layer["params"])
                except ValueError as error:
                    plan = []
                    errors.append(f"layer {layer['name']}: {error}")
                plans[index] = [f"{layer['name']}.{buffer.name}" for buffer in plan]
            for blob in layer["inputs"]:
                consumed.add(blob)
                if blob in producer:
                    edges.append(dict(producer=producer[blob], tensor=blob, consumer=index))
                else:
                    errors.append(f"layer {layer['name']}: blob {blob} has no earlier producer")
            for blob in layer["outputs"]:
                if blob in producer:
                    errors.append(f"layer {layer['name']}: blob {blob} is produced twice")
                producer[blob] = index
            if layer["type"] in ("Input", "pnnx.Input"):
                inputs += layer["outputs"]
            shapes.update(shape_hints(layer))
            for key, signature in layer["params"].items():
                if key[:1] == "#":
                    shapes[key[1:]] = meta.pnnx_type(str(signature))[1]
            nodes.append(
                dict(
                    index=index, name=layer["name"], op_type=layer["type"], inputs=list(layer["inputs"]),
                    outputs=list(layer["outputs"]), initializers=plans.get(index, []), attributes=attributes(layer, binary),
                )
            )
        outputs = [blob for blob in producer if blob not in consumed]
        outputs += [blob for layer in self.layers() if layer["type"] == "pnnx.Output" for blob in layer["inputs"]]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, shapes=shapes, errors=errors)
