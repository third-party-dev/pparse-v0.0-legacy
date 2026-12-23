"""Tengine tm2: nodes, tensors (with quantization) and the buffers that hold constant data."""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

_DTYPES = {0: ("F32", 4), 1: ("F16", 2), 2: ("I8", 1), 3: ("U8", 1), 4: ("I32", 4), 5: ("I16", 2)}
_LAYOUTS = {0: "NCHW", 1: "NHWC"}
_KINDS = {0: "unknown", 1: "variable", 2: "constant", 3: "input", 4: "dependency"}
# TM2_Model.orig_format as Netron names it (source/tengine.js).
_SOURCES = (
    "", "Tengine", "Caffe", "ONNX", "MXNet", "TensorFlow", "TensorFlow Lite", "Darknet", "DLA", "ncnn", "MegEngine",
    "OneFlow", "Horizon", "Bitman",
)


class Tengine(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.tengine"
    RESULT_KEY = "tengine"
    DEFAULT_NAME = "unnamed.tmfile"

    def _graphs(self) -> List[dict]:
        return self.root_node().value.get("subgraphs", [])

    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        source = value.get("source_format")
        return dict(
            version=value.get("version"), model_name=value.get("model_name"), sub_format=value.get("sub_format"),
            source_format=_SOURCES[source] if source is not None and source < len(_SOURCES) else source,
            subgraphs=[
                dict(
                    name=g["name"], graph_layout=_LAYOUTS.get(g["graph_layout"], g["graph_layout"]),
                    model_layout=_LAYOUTS.get(g["model_layout"], g["model_layout"]),
                    nodes=len(g["nodes"]), tensors=len(g["tensors"]),
                )
                for g in self._graphs()
            ],
        )

    def tensors(self) -> List[Dict[str, Any]]:
        """Every tensor; only constants have ``data``. ``offset`` is relative to the file."""
        window = SourceWindow(self._extraction)
        found = []
        for number, graph in enumerate(self._graphs()):
            buffers = graph["buffers"]
            for tensor in graph["tensors"]:
                dtype, width = _DTYPES.get(tensor["data_type"], (None, None))
                count = 1
                for dim in tensor["shape"]:
                    count *= max(dim, 0)
                record = dict(
                    subgraph=number, name=tensor["name"], type=dtype, shape=tensor["shape"],
                    kind=_KINDS.get(tensor["kind"], tensor["kind"]), quant=tensor["quant"],
                    offset=None, nbytes=count * width if width else None, data=None,
                )
                index = tensor["buffer"]
                if record["kind"] == "constant" and index is not None and index < len(buffers):
                    buffer = buffers[index]
                    if buffer["offset"] and buffer["size"]:
                        record["offset"] = buffer["offset"]
                        data = window.read(window.start + buffer["offset"], buffer["size"])
                        record["data"] = data if len(data) == buffer["size"] else None
                        if record["nbytes"] != buffer["size"]:
                            record.update(size_mismatch=buffer["size"])
                found.append(record)
        return found

    def graph(self) -> Dict[str, Any]:
        """Constant and input nodes are kept, so every edge has a producer."""
        nodes, edges, inputs, outputs, errors = [], [], [], [], []
        for number, graph in enumerate(self._graphs()):
            tensors = graph["tensors"]
            first = len(nodes)

            def name(index: int) -> str:
                if index >= len(tensors):
                    errors.append(f"tensor index {index} is out of range")
                    return f"#{index}"
                return tensors[index]["name"] or f"#{index}"

            producer: Dict[int, int] = {}
            for node in graph["nodes"]:
                for index in node["outputs"]:
                    producer[index] = len(nodes)
                attributes = dict(node["params"], **node.get("attrs", {}))
                nodes.append(
                    dict(
                        index=len(nodes), subgraph=number, name=node["name"], op_type=node["op_type"],
                        inputs=[name(i) for i in node["inputs"]], outputs=[name(i) for i in node["outputs"]],
                        attributes=attributes,
                    )
                )
            for position, node in enumerate(graph["nodes"]):
                for index in node["inputs"]:
                    if index in producer:
                        edges.append(dict(producer=producer[index], tensor=name(index), consumer=first + position))
                    elif index < len(tensors) and tensors[index]["kind"] != 2:
                        errors.append(f"tensor {name(index)} of node {first + position} has no source")
            for key, target in (("inputs", inputs), ("outputs", outputs)):
                for index in graph[key]:  # node indices
                    if index < len(graph["nodes"]):
                        target += nodes[first + index]["outputs"]
                    else:
                        errors.append(f"graph {key[:-1]} node {index} is out of range")
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, errors=errors)
