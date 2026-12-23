"""Core ML: description and provenance, neural-network and MIL graphs, weights from ``weight.bin``."""

from __future__ import annotations

import io
import json
import os
import struct
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.coreml.state import ALIGNMENT, SENTINEL
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.steps import Steps, drive
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.espresso import _plain

# MILBlob::BlobDataType -> (dtype, bits)
BLOB_TYPES = {
    1: ("F16", 16), 2: ("F32", 32), 3: ("U8", 8), 4: ("I8", 8), 5: ("BF16", 16), 6: ("I16", 16), 7: ("U16", 16),
    8: ("I4", 4), 9: ("U1", 1), 10: ("U2", 2), 11: ("U4", 4), 12: ("U3", 3), 13: ("U6", 6), 14: ("I32", 32),
    15: ("U32", 32), 16: ("F8_E4M3FN", 8), 17: ("F8_E5M2", 8),
}
# MILSpec.DataType
MIL_TYPES = {
    1: "BOOL", 2: "STRING", 10: "F16", 11: "F32", 12: "F64", 13: "BF16", 21: "I8", 22: "I16", 23: "I32",
    24: "I64", 25: "I4", 31: "U8", 32: "U16", 33: "U32", 34: "U64", 35: "U4", 36: "U2", 37: "U1", 38: "U6",
    39: "U3", 40: "F8_E4M3FN", 41: "F8_E5M2",
}
_WEIGHT_FIELDS = {"floatValue": "F32", "float16Value": "F16", "int8RawValue": "I8", "rawValue": None}
_NETWORKS = ("neuralNetwork", "neuralNetworkClassifier", "neuralNetworkRegressor")
_LAYER_KEYS = {"name", "input", "output", "inputTensor", "outputTensor", "isUpdatable"}


def _get(value: Any) -> Any:
    """One level of a lazy tree; deferred payloads deeper down stay unread."""
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def _field(message: Any, name: str, default: Any = None) -> Any:
    message = _get(message)
    found = message.get(name) if isinstance(message, dict) else None
    return default if found is None else _get(found)


def _flat(values: List[Any]) -> List[Any]:
    """A repeated field: items, or one list per packed run."""
    out: List[Any] = []
    for item in values:
        item = _get(item)
        out.extend(item) if isinstance(item, list) else out.append(item)
    return out


def _items(message: Any, name: str) -> List[Any]:
    return _flat(_field(message, name, []))


def _map(message: Any, name: str) -> Dict[str, Any]:
    return {_field(entry, "key", ""): _field(entry, "value") for entry in _items(message, name)}


class CoreMl(View):
    """``weights``: a ``weights/`` directory, or ``{reference: bytes}``; found beside a model file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.coreml"
    RESULT_KEY = "coreml"
    DEFAULT_NAME = "model.mlmodel"

    def __init__(self, weights: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._weights = weights
        self._base: Optional[str] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        """A model or weight file, a ``Manifest.json``, or a ``.mlpackage`` directory."""
        if os.path.isdir(fpath):
            fpath = os.path.join(fpath, "Manifest.json")
        if os.path.basename(fpath) == "Manifest.json":
            fpath = self._root_model(fpath)
        self._base = os.path.dirname(os.path.abspath(fpath))
        return super().open_fpath(fpath, recursion=recursion)

    @staticmethod
    def _root_model(manifest: str) -> str:
        with open(manifest, "rb") as handle:
            found = json.loads(handle.read(1 << 22))
        try:
            relative = found["itemInfoEntries"][found["rootModelIdentifier"]]["path"]
        except (KeyError, TypeError) as error:
            raise pparse.UnsupportedFormatException("package manifest names no root model") from error
        data = os.path.join(os.path.dirname(os.path.abspath(manifest)), "Data")
        path = os.path.realpath(os.path.join(data, str(relative)))
        if not path.startswith(os.path.realpath(data) + os.sep):
            raise pparse.UnsupportedFormatException("package manifest path leaves the package")
        return path

    def kind(self) -> str:
        return self.root_node().value.get("kind", "")

    def regions(self) -> List[Dict[str, Any]]:
        window = SourceWindow(self._extraction)
        found = []
        for region in self.root_node().value.get("regions", []):
            region = dict(region)
            if region["length"] is None:
                region["length"] = window.remaining(window.start + region["offset"])
            found.append(region)
        return found

    def model(self) -> Any:
        return _get(self.root_node().value.get("model")) if self.kind() == "model" else None

    def metadata(self) -> Dict[str, Any]:
        if self.kind() == "manifest":
            return dict(kind="manifest", **_plain(self.root_node().value["json"]))
        if self.kind() != "model":
            value = self.root_node().value
            return dict(kind=self.kind(), count=value.get("count"), version=value.get("version"))
        model = self.model()
        description = _field(model, "description", {})
        metadata = _field(description, "metadata", {})
        return dict(
            kind="model",
            specification_version=_field(model, "specificationVersion"),
            model_type=self._model_type(model),
            short_description=_field(metadata, "shortDescription"),
            version=_field(metadata, "versionString"),
            author=_field(metadata, "author"),
            license=_field(metadata, "license"),
            user_defined=_map(metadata, "userDefined"),
            inputs=self._features(description, "input"),
            outputs=self._features(description, "output"),
        )

    @staticmethod
    def _features(description: Any, side: str) -> List[Dict[str, Any]]:
        features = []
        for feature in _items(description, side):
            kind = _field(feature, "type", {})
            name = next((key for key in kind if key.endswith("Type")), None) if isinstance(kind, dict) else None
            record = dict(name=_field(feature, "name"), type=name)
            if name == "multiArrayType":
                record["shape"] = list(_items(_field(kind, name), "shape"))
            features.append(record)
        return features

    @staticmethod
    def _model_type(model: Any) -> Optional[str]:
        known = {"specificationVersion", "description", "isUpdatable"}
        return next((key for key in model or {} if key not in known and not key.startswith("_")), None)

    def _models(self) -> Iterator[Tuple[str, Any]]:
        """``(prefix, Model)``: the model, then pipeline members."""
        work = [("", self.model(), 0)]
        while work:
            prefix, model, depth = work.pop(0)
            if model is None:
                continue
            yield prefix, model
            kind = self._model_type(model)
            if kind and kind.startswith("pipeline") and depth < 16:
                body = _field(model, kind)
                pipeline = body if kind == "pipeline" else _field(body, "pipeline")
                for index, child in enumerate(_items(pipeline, "models")):
                    work.append((f"{prefix}model{index}/", child, depth + 1))

    # ---- weight storage ----

    def _storage(self, reference: str) -> Any:
        """The bytes or path of the blob file ``@model_path/...`` names, inside the model directory."""
        relative = reference.replace("@model_path/", "")
        if isinstance(self._weights, dict):
            return self._weights.get(relative)
        root = self._weights or (self._base and os.path.join(self._base, "weights"))
        if not root:
            return None
        root = os.path.realpath(root)
        relative = relative[len("weights/") :] if relative.startswith("weights/") else relative
        path = os.path.realpath(os.path.join(root, relative))
        return path if path.startswith(root + os.sep) and os.path.isfile(path) else None

    def blob(self, reference: str, offset: int) -> Optional[Dict[str, Any]]:
        """The ``blob_metadata`` at ``offset`` of a weight file, checked against its size."""
        storage = self._storage(reference)
        if storage is None:
            return None
        handle = io.BytesIO(storage) if isinstance(storage, bytes) else open(storage, "rb")
        with handle:
            total = handle.seek(0, os.SEEK_END)
            if offset % ALIGNMENT or not 0 <= offset <= total - ALIGNMENT:
                return None
            handle.seek(offset)
            sentinel, dtype, size, data, padding = struct.unpack_from("<4sIQQQ", handle.read(ALIGNMENT))
        if sentinel != SENTINEL or data > total or size > total - data:
            return None
        return dict(dtype=dtype, size=size, offset=data, padding_bits=padding)

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        if tensor.get("data_file") is not None:
            storage = self._storage(tensor["data_file"])
            if storage is None or tensor.get("offset") is None:
                return None
            if isinstance(storage, bytes):
                return storage[tensor["offset"] : tensor["offset"] + tensor["nbytes"]]
            with open(storage, "rb") as handle:
                handle.seek(tensor["offset"])
                return handle.read(tensor["nbytes"])
        value = tensor.get("data")
        value = value.value if isinstance(value, pparse.Node) else value
        if isinstance(value, list):
            return struct.pack(f"<{len(value)}f", *value)
        return value

    # ---- tensors and graph ----

    def tensors(self) -> List[Dict[str, Any]]:
        if self.kind() == "weights":
            return [
                dict(
                    name=f"blob@{blob['metadata_offset']}", type=BLOB_TYPES.get(blob["dtype"], (None,))[0], shape=None,
                    offset=blob["offset"], nbytes=blob["size"], data=blob["data"], data_file=None, errors=[],
                )
                for blob in self.root_node().value.get("blobs", [])
            ]
        records: List[Dict[str, Any]] = []
        for prefix, model in self._models():
            kind = self._model_type(model)
            if kind in _NETWORKS:
                self._layer_tensors(prefix, _field(model, kind), records)
            elif kind == "mlProgram":
                for scope, operation in self._operations(_field(model, kind), prefix):
                    if _field(operation, "type") == "const":
                        records.append(self._constant(scope, operation))
        return records

    def _layer_tensors(self, prefix: str, network: Any, records: List[Dict[str, Any]]) -> None:
        """Weight records of every layer, including layers nested in loop and branch layers (``drive``: no recursion)."""
        drive(self._layer_tensors_steps(prefix, network, records))

    def _layer_tensors_steps(self, prefix: str, network: Any, records: List[Dict[str, Any]]) -> Steps:
        for layer in _items(network, "layers"):
            name = prefix + str(_field(layer, "name", ""))
            work = [(key, _get(value)) for key, value in layer.items() if key not in _LAYER_KEYS and key != "name"]
            while work:
                path, value = work.pop(0)
                if not isinstance(value, dict):
                    continue
                present = [key for key in _WEIGHT_FIELDS if key in value]
                for key in present:
                    records.append(self._weight(f"{name}.{path}", key, value))
                if present:
                    continue
                for key, child in value.items():
                    child = _get(child)
                    if key in ("layers",):
                        yield self._layer_tensors_steps(f"{name}/", value, records)
                    elif isinstance(child, dict):
                        work.append((f"{path}.{key}", child))

    def _weight(self, name: str, key: str, message: Dict[str, Any]) -> Dict[str, Any]:
        raw = message[key]
        if isinstance(raw, list):
            raw = _flat(raw)
        offset = nbytes = None
        if isinstance(raw, pparse.Node):
            window = SourceWindow(self._extraction)
            offset = raw._reader._start - window.start
            nbytes = raw.length()
        elif isinstance(raw, (bytes, list)):
            nbytes = len(raw) * (4 if isinstance(raw, list) else 1)
        record = dict(
            name=name, type=_WEIGHT_FIELDS[key], shape=None, offset=offset, nbytes=nbytes, data=raw, data_file=None,
            errors=[],
        )
        quantization = _field(message, "quantization")
        if quantization is not None:
            record["quantization"] = dict(bits=_field(quantization, "numberOfBits"))
        return record

    def _operations(self, program: Any, prefix: str) -> Iterator[Tuple[str, Any]]:
        for function_name, function in _map(program, "functions").items():
            for opset, block in _map(function, "block_specializations").items():
                work = [(f"{prefix}{function_name}/", block, 0)]
                while work:
                    scope, current, depth = work.pop(0)
                    for operation in _items(current, "operations"):
                        yield scope, operation
                        for index, child in enumerate(_items(operation, "blocks")):
                            if depth < 32:
                                work.append((f"{scope}block{index}/", child, depth + 1))

    @staticmethod
    def _value_type(value_type: Any) -> Tuple[Optional[str], Optional[List[Optional[int]]]]:
        tensor = _field(value_type, "tensorType")
        if tensor is None:
            return None, None
        shape = []
        for dimension in _items(tensor, "dimensions"):
            constant = _field(dimension, "constant")
            shape.append(None if constant is None else _field(constant, "size", 0))
        return MIL_TYPES.get(_field(tensor, "dataType")), shape

    def _constant(self, scope: str, operation: Any) -> Dict[str, Any]:
        outputs = _items(operation, "outputs")
        value = _map(operation, "attributes").get("val")
        dtype, shape = self._value_type(_field(value, "type"))
        record = dict(
            name=scope + str(_field(outputs[0], "name", "") if outputs else ""), type=dtype, shape=shape,
            offset=None, nbytes=None, data=None, data_file=None, errors=[],
        )
        reference = _field(value, "blobFileValue")
        if reference is None:
            return record
        record["data_file"] = _field(reference, "fileName", "")
        record["metadata_offset"] = _field(reference, "offset", 0)
        blob = self.blob(record["data_file"], record["metadata_offset"])
        if blob is None:
            record["errors"].append("weight blob unavailable")
            return record
        record.update(offset=blob["offset"], nbytes=blob["size"])
        name, bits = BLOB_TYPES.get(blob["dtype"], (None, None))
        if name != dtype:
            record["errors"].append(f"blob dtype {name} differs from the program's {dtype}")
        if bits and shape is not None and None not in shape:
            count = 1
            for dim in shape:
                count *= dim
            if (count * bits + 7) // 8 != blob["size"]:
                record["errors"].append("blob size differs from the shape")
        return record

    def graph(self) -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        errors: List[str] = []
        inputs: List[str] = []
        outputs: List[str] = []
        model = self.model()
        if model is not None:
            description = _field(model, "description", {})
            inputs = [f["name"] for f in self._features(description, "input")]
            outputs = [f["name"] for f in self._features(description, "output")]
        for prefix, member in self._models():
            kind = self._model_type(member)
            if kind in _NETWORKS:
                for layer in _items(_field(member, kind), "layers"):
                    op = next((key for key in layer if key not in _LAYER_KEYS), None)
                    nodes.append(
                        dict(
                            name=prefix + str(_field(layer, "name", "")), op_type=op, scope=prefix,
                            inputs=list(_items(layer, "input")), outputs=list(_items(layer, "output")),
                        )
                    )
            elif kind == "mlProgram":
                for scope, operation in self._operations(_field(member, kind), prefix):
                    bound = []
                    for name, argument in _map(operation, "inputs").items():
                        for binding in _items(argument, "arguments"):
                            if _field(binding, "name") is not None:
                                bound.append(_field(binding, "name"))
                    nodes.append(
                        dict(
                            op_type=_field(operation, "type"), scope=scope, inputs=bound,
                            outputs=[_field(out, "name") for out in _items(operation, "outputs")],
                            name=scope + str(next((_field(o, "name") for o in _items(operation, "outputs")), "")),
                            # ``val`` is a constant's payload; it is listed by tensors().
                            attributes={
                                key: _plain(value)
                                for key, value in _map(operation, "attributes").items()
                                if key != "val"
                            },
                        )
                    )
        produced: Dict[Tuple[str, str], int] = {}
        edges = []
        for index, node in enumerate(nodes):
            node["index"] = index
            scope = node.pop("scope")
            for tensor in node["inputs"]:
                if (scope, tensor) in produced:
                    edges.append(dict(producer=produced[scope, tensor], tensor=tensor, consumer=index))
            for tensor in node["outputs"]:
                produced[scope, tensor] = index
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
