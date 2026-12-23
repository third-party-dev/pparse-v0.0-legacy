"""DOT graphs, with the op types that the ONNX and torch.fx exporters write into names and labels."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

_ONNX = re.compile(r"^(?:(?P<name>.*)/)?(?P<op>[\w.]+) \(op#(?P<index>\d+)\)")
_FX = re.compile(r"^\{(?:name=%)?(?P<name>[^|]*)\|op_code=(?P<code>get_parameter|buffer|\w+)(?P<rest>.*)\}$", re.DOTALL)
_FX_TENSOR = re.compile(r"torch\.(\w+)\[([0-9, ]*)\]")
_FX_TARGET = re.compile(r"(?:\\n|\n)\|?target=([^\\\n|]+)|(?:\\n|\n)(?:\\n|\n)([\w.]+)(?:\\n|\n)")
_TORCH_TYPES = {
    "float32": "F32", "float64": "F64", "float16": "F16", "bfloat16": "BF16", "int64": "I64", "int32": "I32",
    "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL",
}


class Dot(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.dot"
    RESULT_KEY = "dot"
    DEFAULT_NAME = "unnamed.dot"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def regions(self) -> List[Dict[str, Any]]:
        window = SourceWindow(self._extraction)
        found = [dict(region) for region in self._value().get("regions", [])]
        for region in found:
            start = region["offset"] - window.start
            region.update(offset=start, length=window.remaining(window.start + start))
        return found

    def exporter(self) -> Optional[str]:
        """``onnx`` (net_drawer), ``torch.fx`` (FxGraphDrawer) or ``None``."""
        for node in self._value().get("nodes", []):
            if _ONNX.match(node["id"]):
                return "onnx"
            if _FX.match(node["attributes"].get("label", "")):
                return "torch.fx"
        return None

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        return dict(
            name=value.get("name"), directed=value.get("directed"), strict=value.get("strict"),
            attributes=dict(value.get("attributes", {})), exporter=self.exporter(),
        )

    def tensors(self) -> List[Dict[str, Any]]:
        """Parameter types and shapes that torch.fx writes into labels; DOT holds no data."""
        records = []
        for node in self._value().get("nodes", []):
            found = _FX.match(node["attributes"].get("label", ""))
            tensor = found and found["code"].startswith(("get_parameter", "buffer")) and _FX_TENSOR.search(found["rest"])
            if tensor:
                records.append(
                    dict(
                        name=found["name"], type=_TORCH_TYPES.get(tensor[1]),
                        shape=[int(dim) for dim in tensor[2].split(",") if dim.strip()], data=None,
                    )
                )
        return records

    def graph(self) -> Dict[str, Any]:
        value = self._value()
        nodes, edges = value.get("nodes", []), value.get("edges", [])
        exporter = self.exporter()
        if exporter == "onnx":
            return self._onnx(nodes, edges)
        ids = {node["id"]: index for index, node in enumerate(nodes)}
        out, inputs, outputs = [], [], []
        for index, node in enumerate(nodes):
            label = node["attributes"].get("label", "")
            found = _FX.match(label) if exporter == "torch.fx" else None
            op = None
            if found:
                code = found["code"]
                target = _FX_TARGET.search(found["rest"])
                op = code
                if code.startswith("call_") and target:
                    op = (target[1] or target[2]).strip()
                elif code.startswith(("get_parameter", "buffer")):
                    op = "buffer" if code.startswith("buffer") else "get_parameter"
                if code == "placeholder":
                    inputs.append(node["id"])
                elif code == "output":
                    outputs.append(node["id"])
            out.append(
                dict(
                    index=index, name=node["id"], op_type=op,
                    inputs=[e["source"] for e in edges if e["target"] == node["id"]], outputs=[node["id"]],
                    attributes=dict(node["attributes"]),
                )
            )
        links = [dict(producer=ids[e["source"]], tensor=e["source"], consumer=ids[e["target"]]) for e in edges]
        return dict(nodes=out, edges=links, inputs=inputs, outputs=outputs, errors=[])

    def _onnx(self, nodes: list, edges: list) -> Dict[str, Any]:
        """``net_drawer`` draws values as octagon nodes between the operators: fold them into edges."""
        blobs = {
            node["id"]: node["attributes"].get("label", node["id"])
            for node in nodes
            if node["attributes"].get("shape") == "octagon"
        }
        out: List[Dict[str, Any]] = []
        position = {}
        for node in nodes:
            found = _ONNX.match(node["id"])
            if node["id"] in blobs:
                continue
            position[node["id"]] = len(out)
            out.append(
                dict(
                    index=len(out), name=(found["name"] if found else node["id"]) or "",
                    op_type=found["op"] if found else None, inputs=[], outputs=[], attributes=dict(node["attributes"]),
                )
            )
        producer, consumers = {}, {}
        for edge in edges:
            source, target = edge["source"], edge["target"]
            if source in position and target in blobs:
                producer[target] = position[source]
                out[position[source]]["outputs"].append(blobs[target])
            elif source in blobs and target in position:
                consumers.setdefault(source, []).append(position[target])
                out[position[target]]["inputs"].append(blobs[source])
        links = [
            dict(producer=producer[blob], tensor=blobs[blob], consumer=consumer)
            for blob, users in consumers.items() if blob in producer for consumer in users
        ]
        return dict(
            nodes=out, edges=links, errors=[],
            inputs=[blobs[b] for b in blobs if b not in producer], outputs=[blobs[b] for b in blobs if b not in consumers],
        )
