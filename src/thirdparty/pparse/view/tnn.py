"""TNN models: the layer graph of a ``.tnnproto`` joined with the weights of its ``.tnnmodel``."""

from __future__ import annotations

import io
import os
from math import prod
from typing import Any, Dict, List, Optional

from thirdparty.pparse.lazy.tnn import meta
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

_SUFFIXES = {".tnnproto": ".tnnmodel", ".tnnmodel": ".tnnproto"}


class Tnn(View):
    """Open either file; ``companion`` (path or bytes) is the other one, by default the file of the same stem."""

    PARSER_MODULE = "thirdparty.pparse.lazy.tnn"
    RESULT_KEY = "tnn"
    DEFAULT_NAME = "unnamed.tnnproto"

    def __init__(self, companion: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._source = companion
        self._other: Optional["Tnn"] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        stem, suffix = os.path.splitext(str(fpath))
        if self._source is None and suffix.lower() in _SUFFIXES:
            candidate = stem + _SUFFIXES[suffix.lower()]
            self._source = candidate if os.path.isfile(candidate) else None
        return super().open_fpath(fpath, recursion=recursion)

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def companion(self) -> Optional["Tnn"]:
        """The other file of the pair as a view; ``None`` when absent or not its counterpart."""
        if self._other is None and self._source is not None:
            other = Tnn(tolerant=self.tolerant)
            if isinstance(self._source, (bytes, bytearray)):
                other.from_bytesio(io.BytesIO(bytes(self._source)), "companion")
            else:
                other.from_data(_file(self._source), fname=str(self._source))
            self._other = other
        if self._other is not None and self._other._value().get("kind") == self._value().get("kind"):
            return None
        return self._other

    def _side(self, kind: str) -> Dict[str, Any]:
        if self._value().get("kind") == kind:
            return self._value()
        other = self.companion()
        return other._value() if other is not None else {}

    def layers(self) -> List[Dict[str, Any]]:
        return self._side("graph").get("layers", [])

    def tensors(self) -> List[Dict[str, Any]]:
        """``<layer>.<buffer>`` records. Version 1 stores no shapes: those of the common layers follow from the graph."""
        weights = self._side("weights")
        layers = {layer["name"]: layer for layer in self.layers()}
        found = []
        for resource in weights.get("resources", []):
            layer = layers.get(resource["name"])
            for buffer in resource["buffers"]:
                if buffer["nbytes"]:
                    found.append(self._tensor(buffer, f"{resource['name']}.{buffer['name']}", resource["name"], layer))
        found += [self._tensor(b, b["name"], None, None) for b in weights.get("constants", []) if b["nbytes"]]
        return found

    @staticmethod
    def _tensor(buffer: Dict[str, Any], name: str, layer_name: Optional[str], layer: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        count = buffer["elem_count"]
        shape, source = buffer["shape"], "file"
        if shape is None or prod(shape) != count:
            stored, shape, source = shape, [count], "element count"
            derived = filter_shape(buffer["name"], count, layer)
            if derived:
                shape, source = derived, "graph"
        else:
            stored = None
        record = dict(
            name=name, layer=layer_name, type=buffer["type"], shape=shape, shape_source=source, elem_count=count,
            offset=buffer["offset"], nbytes=buffer["nbytes"], data=buffer.get("data"),
        )
        if stored:
            record["stored_shape"] = stored  # does not match the byte count
        return record

    def tensor_values(self, record: Dict[str, Any]) -> Any:
        """The tensor as a NumPy array; ``BF16`` is widened to float32."""
        import numpy

        raw = record["data"].value
        if record["type"] == "BF16":
            return (numpy.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(record["shape"])
        kind = {"F32": "<f4", "F16": "<f2", "I8": "i1", "I32": "<i4", "I64": "<i8", "U32": "<u4"}[record["type"]]
        return numpy.frombuffer(raw, kind).reshape(record["shape"])

    def metadata(self) -> Dict[str, Any]:
        """Format versions and counts. TNN files do not name their producer."""
        graph, weights = self._side("graph"), self._side("weights")
        return dict(
            graph_version=graph.get("version"), weights_version=weights.get("version"), layer_count=graph.get("layer_count"),
            blob_count=graph.get("blob_count"), resource_count=weights.get("resource_count"),
            quantized=any(layer["type"].startswith(("Quantized", "DynamicRange")) for layer in self.layers()),
            unsupported=weights.get("unsupported"),
        )

    def graph(self) -> Dict[str, Any]:
        """Layers linked by blob names. A blob without a producer is an error unless it is an input or a constant."""
        value = self._side("graph")
        weights = self._side("weights")
        constants = {buffer["name"] for buffer in weights.get("constants", [])}
        held: Dict[str, List[str]] = {}
        for record in self.tensors():
            if record["layer"] is not None:
                held.setdefault(record["layer"], []).append(record["name"])
        nodes, edges, errors = [], [], []
        inputs = [item["name"] for item in value.get("inputs", [])]
        known, producer = set(inputs) | constants, {}  # type: ignore[var-annotated]
        blobs = set()
        layers = value.get("layers", [])
        for layer in layers:
            blobs.update(layer["inputs"] + layer["outputs"])
            for blob in layer["inputs"]:
                if blob in producer:
                    edges.append(dict(producer=producer[blob], tensor=blob, consumer=layer["index"]))
                elif blob not in known:
                    errors.append(f"layer {layer['name']}: blob {blob} has no earlier producer")
            for blob in layer["outputs"]:
                if blob in producer:
                    errors.append(f"layer {layer['name']}: blob {blob} is produced twice")
                producer[blob] = layer["index"]
            nodes.append(
                dict(
                    index=layer["index"], name=layer["name"], op_type=layer["type"], inputs=list(layer["inputs"]),
                    outputs=list(layer["outputs"]), initializers=held.get(layer["name"], []),
                    attributes=meta.attributes(layer["type"], layer["params"]),
                )
            )
        outputs = list(value.get("outputs", []))
        errors += [f"output {blob} has no producer" for blob in outputs if blob not in producer and blob not in known]
        if value and value.get("layer_count") != len(layers):
            errors.append(f"the header says {value.get('layer_count')} layers, the file has {len(layers)}")
        names = {layer["name"] for layer in layers}
        if value:
            for resource in weights.get("resources", []):
                blob = resource["name"][: -len("_scale_data_")] if resource["type"] == "BlobScale" else None
                if resource["name"] not in names and blob not in blobs | set(inputs):
                    errors.append(f"weights of {resource['name']} belong to no layer")
        shapes = {item["name"]: item["shape"] for item in value.get("inputs", [])}
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, shapes=shapes, errors=errors)

    def regions(self) -> List[Dict[str, Any]]:
        """This file, every byte named, in order."""
        value, size = self._value(), self._extraction._reader.length()
        found: List[Dict[str, Any]] = []

        def add(kind: str, name: str, start: int, end: int, evidence: str) -> None:
            if end > start:
                found.append(dict(kind=kind, name=name, offset=start, length=end - start, evidence=evidence))

        at = 0
        if value.get("kind") == "graph":
            for layer in value["layers"]:
                add("structure", "header" if not found else "separator", at, layer["offset"], "model_packer.cc")
                at = layer["offset"] + layer["length"]
                add("structure", f"layer {layer['name']}", layer["offset"], at, "model_packer.cc")
        else:
            buffers = [(f"{r['name']}.{b['name']}", b) for r in value.get("resources", []) for b in r["buffers"]]
            for name, buffer in buffers + [(b["name"], b) for b in value.get("constants", [])]:
                add("structure", f"before {name}", at, buffer["offset"], "layer header, fields and buffer header")
                at = buffer["offset"] + buffer["nbytes"]
                add("data", name, buffer["offset"], at, "byte count in the buffer header")
        for region in value.get("regions", []):
            add("structure", "record", at, region["offset"], "before the unread part")
            found.append(dict(region))
            at = region["offset"] + region["length"]
        if size is not None:
            add("structure", "end", at, size, "closing quote or empty records")
        return found

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())


def _file(path: Any) -> Any:
    import thirdparty.pparse.lib as pparse

    return pparse.FileData(path=str(path))


def filter_shape(buffer: str, count: int, layer: Optional[Dict[str, Any]]) -> Optional[List[int]]:
    """The shape of version 1 weights (OIHW, as conv_layer_interpreter.cc declares), when it fits the element count."""
    if layer is None:
        return None
    found = meta.attributes(layer["type"], layer["params"])
    kind = meta.TYPE_NAMES.get(layer["type"])
    if buffer == "filter" and kind in ("CONVOLUTION", "CONVOLUTION_1D", "CONVOLUTION_3D"):
        kernel = [found.get(key) for key in ("kernel", "kernel_d", "kernel_h", "kernel_w") if key in found]
        outer = [found.get("output_channel"), *kernel]
        if all(isinstance(item, int) and item > 0 for item in outer) and count % prod(outer) == 0:
            return [outer[0], count // prod(outer), *kernel]
    if buffer == "weight" and kind == "INNER_PRODUCT":
        rows = found.get("num_output")
        if isinstance(rows, int) and rows > 0 and count % rows == 0:
            return [rows, count // rows]
    return None
