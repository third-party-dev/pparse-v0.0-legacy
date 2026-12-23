"""QNN: tensors and graph of a converter ``*_net.json``, with weights from its tar companion."""

from __future__ import annotations

import io
import os
import tarfile
from typing import Any, Dict, List, Optional

from thirdparty.pparse.view.espresso import _plain as plain
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

# Qnn_DataType_t: the low byte reads as the bit width, the high byte as the kind.
_KINDS = {0x00: "I", 0x01: "U", 0x02: "F", 0x03: "SFIXED", 0x04: "UFIXED", 0x05: "BOOL", 0x06: "STRING"}
_TENSOR_TYPES = {0: "input", 1: "output", 3: "native", 4: "static", 5: "null"}


def dtype(code: Any) -> tuple:
    """``(name, bits)`` for a ``Qnn_DataType_t``; ``(None, None)`` when unknown."""
    if not isinstance(code, int) or code >> 8 not in _KINDS:
        return None, None
    kind = _KINDS[code >> 8]
    text = f"{code & 0xFF:x}"
    if kind == "STRING":
        return kind, None
    if not text.isdigit() or int(text) not in (4, 8, 16, 32, 64):
        return None, None
    bits = int(text)
    return ("BOOL" if kind == "BOOL" else f"{kind}{bits}"), bits


class Qnn(View):
    """``weights``: the tar as a path or bytes; ``<m>.bin`` beside ``<m>_net.json`` is found."""

    PARSER_MODULE = "thirdparty.pparse.lazy.qnn"
    RESULT_KEY = "qnn"
    DEFAULT_NAME = "model_net.json"

    def __init__(self, weights: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._weights = weights
        self._members: Optional[Dict[str, tuple]] = None
        self._document: Optional[Dict[str, Any]] = None

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        if self._weights is None and fpath.lower().endswith("_net.json"):
            candidate = fpath[: -len("_net.json")] + ".bin"
            if os.path.isfile(candidate):
                self._weights = candidate
        return super().open_fpath(fpath, recursion=recursion)

    def document(self) -> Dict[str, Any]:
        if self._document is None:
            found = plain(self.root_node().value.get("json"))
            self._document = found if isinstance(found, dict) else {}
        return self._document

    def regions(self) -> List[Dict[str, Any]]:
        value = self.root_node().value
        found = [dict(region) for region in value.get("regions", [])]
        if value.get("kind") != "context" or not found:
            return found
        window = SourceWindow(self._extraction)
        payload = found[-1]
        payload["length"] = window.remaining(window.start + payload["offset"])
        size = value.get("wrapper", {}).get("size")
        if size is not None and payload["length"] is not None and size > payload["length"] + 16:
            found.append(
                dict(kind="missing", name="context truncated", offset=payload["offset"] + payload["length"],
                     length=size - payload["length"] - 16, evidence="wrapper size")
            )
        return found

    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        if value.get("kind") == "context":
            info = dict(kind="context", signature=value.get("signature", b"").hex())
            if "wrapper" in value:
                info["executorch"] = dict(value["wrapper"])
            return info
        keys = ("model.cpp", "model.bin", "converter_command", "copyright_str", "op_types")
        return dict(kind="net", **{key: self.document()[key] for key in keys if key in self.document()})

    def _section(self, name: str) -> Dict[str, Any]:
        graph = self.document().get("graph")
        section = graph.get(name) if isinstance(graph, dict) else None
        return section if isinstance(section, dict) else {}

    def members(self) -> Dict[str, tuple]:
        """Weights tar: member name -> ``(data offset, size)``; a damaged tail is ignored."""
        if self._members is None:
            self._members = {}
            source = self._weights
            if source is not None:
                handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else open(source, "rb")
                with handle:
                    total = handle.seek(0, os.SEEK_END)
                    handle.seek(0)
                    try:
                        with tarfile.open(fileobj=handle, mode="r:") as archive:
                            for member in archive:
                                if member.isreg() and 0 <= member.size <= total - member.offset_data:
                                    self._members[member.name] = (member.offset_data, member.size)
                    except (tarfile.TarError, EOFError, ValueError):
                        pass
        return self._members

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        if tensor.get("inline") is not None or tensor.get("offset") is None:
            return None
        if isinstance(self._weights, (bytes, bytearray)):
            return bytes(self._weights[tensor["offset"] : tensor["offset"] + tensor["nbytes"]])
        with open(self._weights, "rb") as handle:
            handle.seek(tensor["offset"])
            return handle.read(tensor["nbytes"])

    def _tensor_record(self, name: str, info: Dict[str, Any]) -> Dict[str, Any]:
        type_name, bits = dtype(info.get("data_type"))
        shape = list(info.get("dims") or [])
        expected = None
        if bits and all(isinstance(dim, int) and dim >= 0 for dim in shape):
            count = 1
            for dim in shape:
                count *= dim
            expected = (count * bits + 7) // 8
        record = dict(
            name=name, type=type_name, type_code=info.get("data_type"), shape=shape,
            role=_TENSOR_TYPES.get(info.get("type"), info.get("type")), layout=info.get("axis_format"),
            nbytes=expected, offset=None, data_file=None, inline=info.get("data"), errors=[],
        )
        encoding = (info.get("quant_params") or {}).get("scale_offset")
        if (info.get("quant_params") or {}).get("definition") == 1 and encoding:
            record["quantization"] = dict(scale=encoding.get("scale"), offset=encoding.get("offset"))
        member = self.members().get(f"{name}.raw")
        if member is not None:
            record["offset"], size = member
            record["data_file"] = "weights"
            if expected is not None and size != expected:
                record["errors"].append(f"member is {size} bytes, shape needs {expected}")
            record["nbytes"] = size
        return record

    def tensors(self) -> List[Dict[str, Any]]:
        """Graph tensors, then the constant parameters held inline by nodes."""
        records = [self._tensor_record(name, info) for name, info in self._section("tensors").items()]
        seen = {record["name"] for record in records}
        for node in self._section("nodes").values():
            for parameter in (node.get("tensor_params") or {}).values():
                for name, info in parameter.items():
                    if name not in seen:
                        seen.add(name)
                        records.append(self._tensor_record(name, info))
        return records

    def graph(self) -> Dict[str, Any]:
        tensors = self._section("tensors")
        roles = {name: info.get("type") for name, info in tensors.items()}
        nodes, edges, errors, produced = [], [], [], {}
        for index, (name, node) in enumerate(self._section("nodes").items()):
            inputs, outputs = list(node.get("input_names") or []), list(node.get("output_names") or [])
            for tensor in inputs:
                if tensor in produced:
                    edges.append(dict(producer=produced[tensor], tensor=tensor, consumer=index))
                elif roles.get(tensor) not in (0, 4):
                    errors.append(f"node {name}: {tensor} has no producer")
                if tensor not in tensors:
                    errors.append(f"node {name}: {tensor} is not a graph tensor")
            for tensor in outputs:
                produced[tensor] = index
            attributes = {
                key: value
                for parameters in (node.get("scalar_params") or {},)
                for key, typed in parameters.items()
                for value in (next(iter(typed.values()), None),)
            }
            for key, parameter in (node.get("tensor_params") or {}).items():
                attributes[key] = next((info.get("data") for info in parameter.values()), None)
            nodes.append(
                dict(
                    index=index, name=name, op_type=node.get("type"), package=node.get("package"),
                    inputs=inputs, outputs=outputs, attributes=attributes,
                )
            )
        return dict(
            nodes=nodes, edges=edges, errors=errors,
            inputs=[name for name, role in roles.items() if role == 0],
            outputs=[name for name, role in roles.items() if role == 1],
        )
