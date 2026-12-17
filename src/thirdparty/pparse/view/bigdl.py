"""BigDL model, graph and storage views."""

from __future__ import annotations

import hashlib
import math
import sys
from collections import defaultdict
from functools import cached_property
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.lib.memory import admit
from thirdparty.pparse.view.base import View

# Proto DataType IDs differ from the IDs in the companion file.
DTYPES = {
    0: ("I32", "i4", "int_data"),
    1: ("I64", "i8", "long_data"),
    2: ("F32", "f4", "float_data"),
    3: ("F64", "f8", "double_data"),
    4: ("STRING", None, "string_data"),
    5: ("BOOL", "?", "bool_data"),
    6: ("U16", "u2", "int_data"),
    7: ("I16", "i2", "int_data"),
    8: ("BYTES", None, "bytes_data"),
}


def _message(node: Any) -> dict:
    if isinstance(node, pparse.Node) and node.is_loaded() and isinstance(node.value, dict):
        return node.value
    return {}


def _payload_length(node: pparse.Node) -> int:
    length = getattr(node.ctx(), "payload_length", None)
    return node.length() if length is None else length


def _signed32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def _integers(fields: list) -> list[int]:
    return [_signed32(v) for part in fields for v in (part.value if isinstance(part, pparse.Node) else [part])]


def _map(message: dict) -> dict[str, dict]:
    return {
        entry.get("key", ""): _message(entry.get("value"))
        for node in message.get("attr", [])
        if (entry := _message(node))
    }


def _module_name(module: dict) -> str:
    return module.get("name") or module.get("moduleType", "").rsplit(".", 1)[-1] + module.get("namePostfix", "")


def _modules(root: dict) -> Iterator[tuple[int, Optional[int], dict]]:
    pending = [(None, root)]
    index = 0
    while pending:
        parent, module = pending.pop()
        yield index, parent, module
        pending.extend((index, _message(child)) for child in reversed(module.get("subModules", [])))
        index += 1


def _attribute_tensors(attributes: dict[str, dict]) -> Iterator[tuple[str, dict]]:
    pending = list(reversed(list(attributes.items())))
    while pending:
        name, attr = pending.pop()
        if "tensorValue" in attr:
            yield name, _message(attr["tensorValue"])
        children = _map(_message(attr.get("nameAttrListValue")))
        array = _message(attr.get("arrayValue"))
        for idx, node in enumerate(array.get("tensor", [])):
            yield f"{name}[{idx}]", _message(node)
        pending.extend((f"{name}.{key}", value) for key, value in reversed(list(children.items())))
        for idx, item in enumerate(array.get("nameAttrList", [])):
            pending.extend((f"{name}[{idx}].{key}", value) for key, value in _map(_message(item)).items())


def _module_tensors(module: dict) -> Iterator[tuple[str, dict]]:
    for name in ("weight", "bias"):
        if name in module:
            yield name, _message(module[name])
    for index, parameter in enumerate(module.get("parameters", [])):
        yield f"parameters[{index}]", _message(parameter)
    attrs = _map(module)
    attrs.pop("global_storage", None)
    yield from _attribute_tensors(attrs)


def _inline_storages(model: dict) -> tuple[dict, dict]:
    global_map = _map(_message(_map(model).get("global_storage", {}).get("nameAttrListValue")))
    by_tensor, by_storage = {}, {}
    for key, value in global_map.items():
        tensor = _message(value.get("tensorValue"))
        try:
            identifier = int(key)
        except ValueError:
            continue
        storage = _message(tensor.get("storage"))
        if storage:
            by_tensor[identifier] = storage
            storage_id = _signed32(storage.get("id", 0))
            if storage_id != -1:
                by_storage[storage_id] = storage
    return by_tensor, by_storage


def _varints(raw: bytes) -> Iterator[int]:
    value = shift = 0
    for byte in raw:
        value |= (byte & 127) << shift
        if byte < 128:
            if value >= 2**64:
                raise ValueError("BigDL tensor varint exceeds 64 bits")
            yield value
            value = shift = 0
        else:
            shift += 7
            if shift >= 70:
                raise ValueError("BigDL tensor varint exceeds 10 bytes")
    if shift:
        raise ValueError("Incomplete BigDL tensor varint")


class BigDLTensor(pparse.Tensor):
    """A tensor descriptor and its shared storage, loaded on demand."""

    def __init__(self, metadata: dict, parts: list[pparse.Node], code: Optional[str], encoding: str) -> None:
        self.metadata = metadata
        self._parts = parts
        self._code = code
        self._encoding = encoding

    def get_type(self) -> str:
        return self.metadata["type"]

    def get_shape(self) -> list[int]:
        return list(self.metadata["shape"])

    def _fail_if_missing(self) -> None:
        if "missing" in self.metadata:
            raise ValueError(self.metadata["missing"]["evidence"])

    def storage_bytes(self) -> bytes:
        """Return the underlying wire payload, including any unused storage elements."""
        self._fail_if_missing()
        return b"".join(part.value for part in self._parts)

    def as_numpy(self) -> numpy.ndarray:
        self._fail_if_missing()
        if self._code is None:
            raise ValueError("Numeric conversion is unavailable for this BigDL tensor encoding")
        dtype = numpy.dtype((">" if self._encoding == "big" else "<") + self._code)
        if self.metadata["elem_count"] == 0:
            shape = self.get_shape()
            return numpy.empty(shape if shape else (0,), dtype=dtype)

        shape = self.get_shape()
        stride = self.metadata["stride"]
        offset = self.metadata["storage_offset"] - 1
        last = self.metadata["last_element"]
        if self._encoding == "varint":
            raw = []
            for part in self._parts:
                for value in _varints(part.value):
                    if self.get_type() == "BOOL":
                        value = bool(value)
                    else:
                        bits = dtype.itemsize * 8
                        value &= (1 << bits) - 1
                        if dtype.kind == "i" and value & (1 << (bits - 1)):
                            value -= 1 << bits
                    raw.append(value)
                    if len(raw) > last:
                        break
                if len(raw) > last:
                    break
            storage = numpy.asarray(raw, dtype=dtype)
        else:
            # Read only the span needed by the tensor inside one fixed-width payload.
            width = dtype.itemsize
            if len(self._parts) == 1:
                source = self._parts[0]
                length = (last - offset + 1) * width
                admit(length, "BigDL tensor")
                reader = pparse.Range(source._reader.dup(), _payload_length(source))
                reader.seek(source.tell() + offset * width)
                raw = reader.peek(length)
                if len(raw) != length:
                    raise ValueError("Incomplete BigDL tensor storage")
                offset = 0
            else:
                raw = self.storage_bytes()
            storage = numpy.frombuffer(raw, dtype=dtype)
        return numpy.ndarray(
            shape,
            dtype=dtype,
            buffer=storage,
            offset=offset * dtype.itemsize,
            strides=tuple(step * dtype.itemsize for step in stride),
        )

    def get_data_bytes(self) -> bytes:
        return self.as_numpy().tobytes()

    def as_array(self) -> numpy.ndarray:
        return self.as_numpy()


class BigDLWeights(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.bigdl.weights"
    RESULT_KEY = "bigdl_weights"
    DEFAULT_NAME = "weight"

    def verify_checksum(self) -> bool:
        root = self.root_node().value
        if "md5" not in root:
            raise ValueError("BigDL weight checksum is unavailable")
        reader = SourceWindow(self._extraction)
        end = root["digest_offset"]
        digest = hashlib.md5(usedforsecurity=False)
        for offset in range(0, end, 1 << 20):
            length = min(1 << 20, end - offset)
            chunk = reader.read(reader.start + offset, length)
            if len(chunk) != length:
                raise ValueError("Incomplete BigDL weight checksum input")
            digest.update(chunk)
        return digest.digest() == root["md5"]


class BigDL(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.bigdl"
    RESULT_KEY = "bigdl"
    DEFAULT_NAME = "unnamed.bigdl"

    def __init__(
        self, weights: Optional[str] = None, extraction: Optional[pparse.Extraction] = None, tolerant: bool = True
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self.weights = str(weights) if weights is not None else None

    def from_data(self, *args: Any, **kwargs: Any) -> Any:
        self.__dict__.pop("companion", None)
        return super().from_data(*args, **kwargs)

    @cached_property
    def companion(self) -> Optional[BigDLWeights]:
        if self.weights is None or not Path(self.weights).is_file():
            return None
        try:
            return BigDLWeights(tolerant=self.tolerant).open_fpath(self.weights)
        except (OSError, ValueError):
            if not self.tolerant:
                raise
            return None

    def metadata(self) -> dict:
        root = self.root_node().value
        metadata = {
            key: root[key] for key in ("version", "moduleType", "name", "namePostfix", "id", "train") if key in root
        }
        for name in ("module_tags", "module_numerics"):
            attr = _map(root).get(name, {})
            values = _message(attr.get("arrayValue")).get("str")
            if values is not None:
                metadata[name] = values
        return metadata

    def _tensor(self, name: str, tensor: dict, globals_: tuple[dict, dict], external: dict) -> BigDLTensor:
        shape = _integers(tensor.get("size", []))
        stride = _integers(tensor.get("stride", []))
        offset = _signed32(tensor.get("offset", 0))
        tensor_id = _signed32(tensor.get("id", 0))
        storage = _message(tensor.get("storage"))
        storage_id = _signed32(storage.get("id", 0)) if storage else None
        quantized = tensor.get("tensorType", 0) == 1
        dtype, code, lane = DTYPES.get(tensor.get("datatype", 0), ("UNKNOWN", None, ""))
        if quantized:
            dtype, code, lane = "I8", None, "bytes_data"
        elements = 0
        if shape and all(dim > 0 for dim in shape):
            elements = 1
            for dim in shape:
                elements *= dim
                if elements > sys.maxsize:
                    break
        elif not shape and tensor.get("isScalar"):
            elements = 1
        companion_storage = external.get(storage_id)
        inline = storage if storage.get(lane) else globals_[0].get(tensor_id, globals_[1].get(storage_id, {}))
        encoding = "varint" if lane in ("int_data", "long_data", "bool_data") else "little"
        parts = inline.get(lane, [])
        if companion_storage is not None and not parts:
            encoding = "big"
            parts = [companion_storage["data"]]

        width = numpy.dtype(code).itemsize if code else None
        span = sum(_payload_length(part) for part in parts)
        base = source_window((self.companion if encoding == "big" else self)._extraction)[1] if parts else 0
        record = {
            "name": name,
            "type": dtype,
            "shape": shape,
            "stride": stride,
            "elem_count": elements,
            "storage_offset": offset,
            "offset": None,
            "id": tensor_id,
            "storage_id": storage_id,
            "quantized": quantized,
            "storage_regions": [{"offset": part.tell() - base, "length": _payload_length(part)} for part in parts],
            "nbytes": elements * width if width is not None and 0 <= elements <= sys.maxsize // width else None,
            "data_file": self.weights if encoding == "big" else None,
        }
        if quantized:
            record["quantization_regions"] = [
                {"field": key, "offset": part.tell() - base, "length": _payload_length(part)}
                for key in ("int_data", "float_data")
                for part in inline.get(key, [])
            ]

        error = None
        if any(dim < 0 for dim in shape) or (
            not quantized and (len(shape) != len(stride) or any(step < 0 for step in stride))
        ):
            error = "Invalid BigDL tensor dimensions or strides"
        elif elements != _signed32(tensor.get("nElements", elements)) or elements > sys.maxsize:
            error = "BigDL tensor element count disagrees with shape"
        elif elements and not parts:
            error = f"BigDL storage {storage_id!r} is unavailable; an external weight path may be required"
        elif elements and offset < 1 and not quantized:
            error = "Invalid one-based BigDL storage offset"
        elif encoding == "big" and companion_storage["type"] != dtype:
            error = "BigDL companion dtype disagrees with tensor dtype"
        elif encoding != "big" and parts and not quantized and inline.get("datatype", 0) != tensor.get("datatype", 0):
            error = "BigDL inline storage dtype disagrees with tensor dtype"

        if not error and elements and width:
            last = offset - 1 + sum((dim - 1) * step for dim, step in zip(shape, stride))
            if (
                last >= sys.maxsize // width
                or (encoding == "varint" and last >= span)
                or (encoding != "varint" and (span % width or last >= span // width))
            ):
                error = "BigDL tensor view exceeds its storage extent"
            record["last_element"] = last
            if not error and len(parts) == 1 and encoding != "varint":
                record["offset"] = parts[0].tell() - base + (offset - 1) * width
        if error:
            record["missing"] = {
                "kind": "missing",
                "name": self.weights or "BigDL weight storage",
                "offset": None,
                "length": record["nbytes"],
                "evidence": error,
            }
        return BigDLTensor(record, parts, code, encoding)

    def tensors(self) -> Iterator[BigDLTensor]:
        root = self.root_node().value
        inline = _inline_storages(root)
        companion = self.companion
        external = companion.root_node().value.get("storages", {}) if companion else {}
        for index, _, module in _modules(root):
            for name, tensor in _module_tensors(module):
                yield self._tensor(f"{index}:{_module_name(module)}.{name}", tensor, inline, external)

    def tensor_names(self) -> list[str]:
        return [tensor.metadata["name"] for tensor in self.tensors()]

    def tensor(self, name: str) -> BigDLTensor:
        for tensor in self.tensors():
            if tensor.metadata["name"] == name:
                return tensor
        raise ValueError(f"No BigDL tensor named {name!r}")

    def regions(self) -> list[dict]:
        _, start, _ = source_window(self._extraction)
        pending = [self.root_node()]
        unknown = []
        while pending:
            node = pending.pop()
            ctx = node.ctx()
            field = getattr(ctx, "_field", None)
            if field is not None and field.msg_type_name == ".google.protobuf.Any" and field.name == "value":
                unknown.append(
                    {
                        "kind": "opaque",
                        "name": "protobuf Any payload",
                        "offset": node.tell() - start,
                        "length": node.length(),
                        "evidence": "application-specific protobuf type",
                    }
                )
            value = _message(node)
            if not value:
                continue
            for field in value.get("_unknown_fields", []):
                unknown.append(
                    {
                        "kind": "opaque",
                        "name": f"protobuf field {field['number']}",
                        "offset": field["offset"] - start,
                        "length": field["length"],
                        "evidence": "field absent from the published BigDL schema",
                    }
                )
            pending.extend(node.child_nodes())
        return sorted(unknown, key=lambda region: region["offset"])

    def coverage(self) -> dict:
        _, _, size = source_window(self._extraction)
        opaque = sum(region["length"] for region in self.regions())
        return {
            "known": size - opaque if size is not None and self.root_node().is_complete() else None,
            "opaque": opaque,
            "total": size,
        }

    def graph(self) -> dict:
        root = self.root_node().value
        _, base, _ = source_window(self._extraction)
        nodes = []
        scopes = defaultdict(list)
        modules = {}
        for index, parent, module in _modules(root):
            modules[index] = module
            scopes[parent].append(index)
            attributes = _map(module)
            attributes.pop("global_storage", None)
            nodes.append(
                {
                    "index": index,
                    "name": _module_name(module),
                    "op_type": module.get("moduleType"),
                    "module_id": _signed32(module.get("id", 0)),
                    "parent": parent,
                    "parameters": [f"{index}:{_module_name(module)}.{name}" for name, _ in _module_tensors(module)],
                    "attributes": {key: _graph_value(value, base) for key, value in attributes.items()},
                }
            )

        result = {"nodes": nodes, "scopes": [], "diagnostics": []}
        for parent, children in scopes.items():
            if parent is None:
                continue
            by_name = defaultdict(list)
            for index in children:
                by_name[nodes[index]["name"]].append(index)
            attrs = _map(modules[parent])
            scope = {"parent": parent, "nodes": children, "edges": [], "inputs": [], "outputs": []}

            def resolve(name: str) -> Optional[int]:
                matches = by_name.get(name, [])
                if len(matches) == 1:
                    return matches[0]
                result["diagnostics"].append({"scope": parent, "reference": name, "matches": matches})
                return None

            for index in children:
                prefix = nodes[index]["name"]
                ports = _map(_message(attrs.get(prefix + "_edges", {}).get("nameAttrListValue")))
                inputs = []
                for name in modules[index].get("preModules", []):
                    source = resolve(name)
                    port = ports.get(name, {}).get("int32Value")
                    edge = {
                        "source": source,
                        "target": index,
                        "name": name,
                        "port": _signed32(port) if port is not None else None,
                    }
                    inputs.append(edge)
                    scope["edges"].append(edge)
                nodes[index]["inputs"] = inputs
            for key, label in (("inputNames", "inputs"), ("outputNames", "outputs")):
                names = _message(attrs.get(key, {}).get("arrayValue")).get("str", [])
                scope[label] = [{"name": name, "index": resolve(name)} for name in names]
            result["scopes"].append(scope)
        return result


def _graph_value(value: Any, base: int, depth: int = 0) -> Any:
    if isinstance(value, pparse.Node):
        if not value.is_loaded() or isinstance(value.value, bytes) or depth >= 64:
            length = getattr(value.ctx(), "payload_length", None)
            return {"offset": value.tell() - base, "length": value.length() if length is None else length}
        return _graph_value(value.value, base, depth + 1)
    if isinstance(value, dict):
        return {key: _graph_value(item, base, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_graph_value(item, base, depth + 1) for item in value]
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value
