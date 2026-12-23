"""DL4J model zip view: configuration summary, ND4J arrays and per-layer parameter tensors."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View

NUMPY = {"F32": ">f4", "F64": ">f8", "F16": ">f2", "I32": ">i4", "I64": ">i8", "I16": ">i2", "I8": "i1", "U8": "u1",
         "U16": ">u2", "U32": ">u4", "U64": ">u8", "BOOL": "?"}


class Dl4jTensor(pparse.Tensor):
    """One parameter slice of ``coefficients.bin`` (big-endian)."""

    def __init__(self, name: str, info: Dict[str, Any], node: Any) -> None:
        self.name = name
        self._info = info
        self._node = node

    def get_type(self) -> str:
        return self._info["type"]

    def get_shape(self) -> List[int]:
        return list(self._info["shape"])

    def get_offsets(self) -> List[int]:
        return [self._info["offset"], self._info["offset"] + self._info["nbytes"]]

    def get_data_bytes(self) -> bytes:
        if self._node is None:
            raise ValueError(f"Tensor {self.name!r}: {self._info.get('data', 'data unavailable')}")
        return self._node.value

    def as_array(self) -> Any:
        return self.as_numpy()

    def as_numpy(self) -> numpy.ndarray:
        code = NUMPY.get(self.get_type())
        if code is None:
            raise ValueError(f"no NumPy dtype for {self.get_type()}")
        flat = numpy.frombuffer(self.get_data_bytes(), dtype=code)
        return flat.reshape(self.get_shape(), order="F" if self._info["order"] == "f" else "C")


class Dl4j(View):
    """A DL4J ``ModelSerializer`` zip."""

    PARSER_MODULE = "thirdparty.pparse.lazy.dl4j"
    RESULT_KEY = "dl4j"
    DEFAULT_NAME = "unnamed.zip"

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def metadata(self) -> Dict[str, Any]:
        return self._value()["metadata"]

    def config(self) -> Dict[str, Any]:
        return self._value()["config"]

    def layers(self) -> List[Dict[str, Any]]:
        return self._value()["config"]["layers"]

    def arrays(self) -> Dict[str, Any]:
        return self._value()["arrays"]

    def regions(self) -> List[Dict[str, Any]]:
        return self._value()["regions"]

    def diagnostics(self) -> List[str]:
        return self._value()["diagnostics"]

    def tensor_names(self) -> List[str]:
        return list(self._value()["tensor_info"])

    def graph(self) -> Dict[str, Any]:
        """Layers and vertices with name-keyed edges (``pparse-graph`` shape); ``tensors`` lists each layer's slices."""
        from thirdparty.pparse.lazy.dl4j.meta import config_graph

        tensors: Dict[str, List[str]] = {}
        for name, info in self._value()["tensor_info"].items():
            tensors.setdefault(info["layer"], []).append(name)
        return config_graph(self.config(), tensors)

    def updater_names(self) -> List[str]:
        """``<param>/<component>`` slices of ``updaterState.bin`` (e.g. ``layer0.W/M``)."""
        return list(self._value().get("updater_info", {}))

    def updater_tensor(self, name: str) -> Dl4jTensor:
        v = self._value()
        if name not in v.get("updater_info", {}):
            raise ValueError(f"No updater state found with name: {name}")
        return Dl4jTensor(name, v["updater_info"][name], v["updater_tensors"].get(name))

    def tensor(self, name: str) -> Dl4jTensor:
        v = self._value()
        if name not in v["tensor_info"]:
            raise ValueError(f"No tensor found with name: {name}")
        return Dl4jTensor(name, v["tensor_info"][name], v["tensors"].get(name))
