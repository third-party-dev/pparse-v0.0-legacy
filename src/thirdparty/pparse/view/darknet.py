"""Darknet views: weights (tensors laid out by the cfg) and cfg (sections, layout, graph)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import meta
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View


class DarknetTensor(pparse.Tensor):
    """One float32 tensor of a Darknet weights file (``<layer>.<part>``)."""

    def __init__(self, name: str, shape: List[int], node: pparse.Node, offset: int, nbytes: int) -> None:
        self.name = name
        self._shape = shape
        self._node = node
        self.offset = offset
        self.nbytes = nbytes

    def get_type(self) -> str:
        return "F32"

    def get_shape(self) -> List[int]:
        return list(self._shape)

    def get_offsets(self) -> List[int]:
        return [self.offset, self.offset + self.nbytes]

    def get_data_bytes(self) -> bytes:
        return self._node.value

    def as_array(self) -> Any:
        return self.as_numpy()

    def as_numpy(self) -> numpy.ndarray:
        return numpy.frombuffer(self.get_data_bytes(), dtype="<f4").reshape(self._shape)


class Darknet(View):
    """Darknet ``.weights``; the layout comes from ``cfg`` (a path), a scan group member or the sibling ``<stem>.cfg``."""

    PARSER_MODULE = "thirdparty.pparse.lazy.darknet"
    RESULT_KEY = "darknet"
    DEFAULT_NAME = "unnamed.weights"

    def __init__(self, cfg: Optional[str] = None, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self.cfg = cfg

    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {"cfg": self.cfg} if self.cfg else {}

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def header(self) -> Dict[str, Any]:
        return dict(self._value()["header"])

    def size(self) -> Optional[int]:
        return source_window(self._extraction)[2]

    def layers(self) -> List[Dict[str, Any]]:
        """Per layer: index, type, shapes, offset, nbytes and ``status`` (present / partial / missing in the file)."""
        size = self.size()
        out = []
        for layer in self._value().get("layers", []):
            end = layer["offset"] + layer["nbytes"]
            if size is None or end <= size:
                status = "present"
            elif layer["offset"] < size:
                status = "partial"
            else:
                status = "missing"
            if not layer["nbytes"]:
                status = "no weights"
            out.append({k: v for k, v in layer.items() if k != "tensors"} | dict(status=status, tensors=list(layer["tensors"])))
        return out

    def tensor_names(self) -> List[str]:
        return [f"{layer['index']}.{name}" for layer in self._value().get("layers", []) for name in layer["tensors"]]

    def tensor(self, name: str) -> DarknetTensor:
        index, _, part = name.partition(".")
        for layer in self._value().get("layers", []):
            if str(layer["index"]) == index and part in layer["tensors"]:
                offset = layer["offset"]
                for key in layer["tensors"]:
                    count = 1
                    for d in layer["shapes"][key]:
                        count *= d
                    if key == part:
                        return DarknetTensor(name, layer["shapes"][key], layer["tensors"][key], offset, 4 * count)
                    offset += 4 * count
        raise ValueError(f"No tensor found with name: {name}")

    def status(self) -> Dict[str, Any]:
        """Expected, available and trailing bytes, and the first layer that is not fully present."""
        value = self._value()
        size = self.size()
        first = next((layer["index"] for layer in self.layers() if layer["status"] in ("partial", "missing")), None)
        return dict(
            expected_bytes=value.get("expected_bytes", value.get("next_offset")), size=size,
            trailing_bytes=value.get("trailing_bytes"), first_incomplete_layer=first,
            unsupported=value.get("unsupported"), cfg_source=value.get("cfg_source"),
        )  # fmt: skip

    def cfg_sections(self) -> List[Dict[str, Any]]:
        cfg = self._value().get("cfg")
        return [] if cfg is None else [section.value for section in cfg.value["sections"]]

    def graph(self) -> Dict[str, Any]:
        sections = self.cfg_sections()
        if not sections:
            return dict(inputs=[], nodes=[], edges=[], outputs=[], errors=["no cfg: a weights file alone has no layers"])
        specs, errors = meta.partial_layout(sections, self._value()["header"]["transpose"])
        return dict(meta.graph(sections, specs), errors=errors)

    def regions(self) -> List[Dict[str, Any]]:
        """Header, every tensor, then bytes the cfg does not explain."""
        value, size = self._value(), self.size()
        if size is None or "data_start" not in value:
            return []
        found = [dict(kind="structure", name="header", offset=0, length=value["data_start"], evidence="version triple and seen counter")]
        at = value["data_start"]
        for name in self.tensor_names():
            tensor = self.tensor(name)
            length = min(tensor.nbytes, size - at)
            if length > 0:
                found.append(dict(kind="data", name=name, offset=at, length=length, evidence="cfg layer order"))
            at += tensor.nbytes
        if at < size:
            name = "payload without a cfg" if value.get("cfg") is None else "after the laid out layers"
            found.append(dict(kind="opaque", name=name, offset=at, length=size - at, evidence="no layout"))
        elif at > size:
            found.append(dict(kind="missing", name="cut weights", offset=size, length=at - size, evidence="cfg layer order"))
        return found

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage([region for region in self.regions() if region["kind"] != "missing"])


class DarknetCfg(View):
    """Darknet ``.cfg``: sections, the layout they imply (shapes, tensors, expected ``.weights`` size) and the layer graph."""

    PARSER_MODULE = "thirdparty.pparse.lazy.darknet.cfg"
    RESULT_KEY = "darknet_cfg"
    DEFAULT_NAME = "unnamed.cfg"

    def sections(self) -> List[Dict[str, Any]]:
        return [section.value for section in self.root_node().value["sections"]]

    def layout(self, transpose: bool = False) -> List[meta.LayerSpec]:
        return meta.plan_layout(self.sections(), transpose)

    def expected_bytes(self, major: int = 0, minor: int = 2, transpose: bool = False) -> int:
        """Size of the ``.weights`` file for a header of version ``major.minor``."""
        seen_size = meta.header_layout(major, minor)[0]
        return meta.HEADER_BYTES + seen_size + 4 * meta.total_floats(self.layout(transpose))

    def graph(self) -> Dict[str, Any]:
        sections = self.sections()
        specs, errors = meta.partial_layout(sections)
        return dict(meta.graph(sections, specs), errors=errors)
