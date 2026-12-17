from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.safetensors.meta import DTYPES
from thirdparty.pparse.view.base import View


def _value(value: Any) -> Any:
    return value.value if isinstance(value, pparse.Node) else value


class _TensorView(pparse.Tensor):
    def __init__(self, name: str, record: dict[str, Any]) -> None:
        self._name = name
        self._record = record

    def _header_field(self, key: str) -> Any:
        descriptor = _value(self._record.get("header"))
        if not isinstance(descriptor, dict) or key not in descriptor:
            raise ValueError(f"Tensor {self._name!r} has no {key}")
        return _value(descriptor[key])

    def get_type(self) -> str:
        return self._header_field("dtype")

    def get_shape(self) -> list[int]:
        return self._header_field("shape")

    def get_data_bytes(self) -> bytes:
        data = self._record.get("data")
        if not isinstance(data, pparse.Node):
            message = data.get("evidence") if isinstance(data, dict) else self._record.get("error")
            raise ValueError(f"Tensor {self._name!r}: {message or 'data unavailable'}")
        self._data = data.value
        return self._data

    def as_array(self) -> tuple:
        return tuple(self.as_numpy().ravel().tolist())

    def as_numpy(self) -> numpy.ndarray:
        dtype = self.get_type()
        _, code = DTYPES.get(dtype, (None, None))
        if code is None:
            raise ValueError(f"NumPy conversion is unavailable for Safetensors dtype {dtype!r}; use get_data_bytes()")
        return numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype("<" + code)).reshape(self.get_shape())


class Tensor(_TensorView):
    def __init__(self, safetensors: SafeTensors, node_map: pparse.Node, name: Optional[str] = None) -> None:
        if name is None:
            name = next(key for key, descriptor in safetensors.header().items() if descriptor is node_map)
        root = safetensors.root_node().value
        record = dict(root.get("tensor_info", {}).get(name, {}))
        record.update(header=node_map, data=root.get("tensors", {}).get(name))
        super().__init__(name, record)

    def get_offsets(self) -> list[int]:
        return self._header_field("data_offsets")


class SafeTensors(View):
    """A Safetensors file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.safetensors"
    RESULT_KEY = "safetensors"
    DEFAULT_NAME = "unnamed.safetensors"

    def header_length(self) -> int:
        return self.root_node().value["header_length"]

    def header(self) -> dict[str, Any]:
        header = self.root_node().value.get("header")
        if header is None or not header.is_complete():
            raise ValueError("Safetensors header is unavailable")
        return header.value.value

    def metadata(self) -> dict[str, str]:
        root = self.root_node().value
        if "metadata" in root:
            return root["metadata"]
        return _value(self.header().get("__metadata__")) or {}

    def tensor(self, name: str) -> Tensor:
        header = self.header()
        if name == "__metadata__" or name not in header:
            raise ValueError(f"No tensor found with name: {name}")
        return Tensor(self, header[name], name)

    def tensor_names(self) -> list[str]:
        return [name for name in self.header() if name != "__metadata__"]

    def coverage(self) -> dict[str, Optional[int]]:
        return self.root_node().value["coverage"]

    def as_arc_hash(self, hashed_data_path: Optional[str] = None) -> str:
        result = {}
        for name in sorted(self.tensor_names()):
            tensor = self.tensor(name)
            result[name] = {"dtype": tensor.get_type(), "shape": tensor.get_shape()}

        raw = json.dumps(result, separators=(",", ":")).encode("utf-8")
        if hashed_data_path is not None:
            with open(hashed_data_path, "wb") as fobj:
                fobj.write(raw)
        return hashlib.sha256(raw).hexdigest()


class SafeTensorsIndexTensor(_TensorView):
    """A tensor resolved through a Safetensors index."""


class SafeTensorsIndex(View):
    """A sharded Safetensors model."""

    PARSER_MODULE = "thirdparty.pparse.lazy.safetensors.index"
    RESULT_KEY = "safetensors_index"
    DEFAULT_NAME = "unnamed.index.json"

    def metadata(self) -> Any:
        root = self.root_node().value
        if "metadata" in root:
            return root["metadata"]
        index = root.get("index")
        if isinstance(index, pparse.Node) and index.is_complete():
            return _value(index.value.value.get("metadata"))
        return None

    def tensor(self, name: str) -> SafeTensorsIndexTensor:
        return SafeTensorsIndexTensor(name, self.root_node().value["tensors"][name])

    def tensor_names(self) -> list[str]:
        return list(self.root_node().value["tensors"])
