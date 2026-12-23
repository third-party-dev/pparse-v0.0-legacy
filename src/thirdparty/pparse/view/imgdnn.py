"""IMGDNN IR files: header, nested NNVM graph JSON or TVM parameters (docs/formats/FORMAT-imgdnn.md)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.imgdnn import HEADER_LENGTH, SDK_VERSION
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import coverage
from thirdparty.pparse.view.mxnet import _plain
from thirdparty.pparse.view.tvm import TvmTensor

EVIDENCE_HEADER = "libimgdnn.so imgdnnCreateNetworkFromIR header check (static, E4)"
EVIDENCE_BODY = {
    "arch": "NNVM graph JSON after the header (libimgdnn.so JSON loader, static; no vendor sample)",
    "params": "TVM parameter list after the header (inferred from libimgdnn.so, loader not traced; no vendor sample)",
}


def nnvm_graph(doc: Any) -> Dict[str, Any]:
    """Nodes, edges, arguments and heads of an NNVM graph JSON document; bad references go to ``errors``."""
    if not isinstance(doc, dict) or not isinstance(doc.get("nodes"), list):
        return {}
    nodes = doc["nodes"]
    graph: Dict[str, Any] = {"nodes": [], "arguments": [], "outputs": [], "edges": [], "errors": []}
    rows = doc.get("node_row_ptr")
    rows_ok = (
        isinstance(rows, list)
        and len(rows) == len(nodes) + 1
        and all(type(row) is int for row in rows)
        and rows[0] == 0
        and all(a <= b for a, b in zip(rows, rows[1:]))
    )
    if rows is not None and not rows_ok:
        graph["errors"].append("invalid node_row_ptr")

    def ref(value: Any, label: str) -> Optional[Dict[str, int]]:
        if isinstance(value, list) and len(value) in (2, 3) and all(type(v) is int for v in value):
            source, output = value[:2]
            if 0 <= source < len(nodes) and output >= 0 and (not rows_ok or output < rows[source + 1] - rows[source]):
                return {"node": source, "output": output, "version": value[2] if len(value) == 3 else 0}
        graph["errors"].append(f"invalid {label}")
        return None

    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            graph["errors"].append(f"node {i} is not an object")
            continue
        attributes = node.get("attrs", node.get("attr", {}))
        inputs = node.get("inputs", [])
        if not isinstance(inputs, list):
            graph["errors"].append(f"node {i} inputs is not a list")
            inputs = []
        refs = [r for slot, value in enumerate(inputs) if (r := ref(value, f"node {i} input {slot}")) is not None]
        graph["nodes"].append(
            {"index": i, "name": node.get("name"), "op_type": node.get("op"), "inputs": refs, "attributes": attributes}
        )
        for slot, r in enumerate(refs):
            graph["edges"].append({"producer": r["node"], "output": r["output"], "consumer": i, "input": slot})
    for arg in doc.get("arg_nodes", []) if isinstance(doc.get("arg_nodes"), list) else []:
        if type(arg) is int and 0 <= arg < len(nodes) and isinstance(nodes[arg], dict) and nodes[arg].get("op") == "null":
            graph["arguments"].append(arg)
        else:
            graph["errors"].append(f"invalid argument node {arg!r}")
    heads = doc.get("heads", [])
    graph["outputs"] = [r for k, v in enumerate(heads if isinstance(heads, list) else []) if (r := ref(v, f"head {k}"))]
    return graph


class Imgdnn(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.imgdnn"
    RESULT_KEY = "imgdnn"
    DEFAULT_NAME = "unnamed.dnn"

    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def _size(self) -> int:
        window = SourceWindow(self._extraction)
        return window.remaining(window.start) or 0

    def version(self) -> Optional[str]:
        version = self._value().get("version")
        return f"{version['major']}.{version['minor']}" if version else None

    def kind(self) -> Optional[str]:
        """``arch`` (NNVM graph JSON), ``params`` (TVM parameters), ``unknown``, or ``None`` before the body is read."""
        return self._value().get("body")

    def child(self) -> Optional[pparse.Node]:
        return self._value().get("child")

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        return {"format": "imgdnn", "size": self._size(), "header": value.get("header"), "ir_version": self.version(),
                "body": self.kind()}  # fmt: skip

    def document(self) -> Any:
        child = self.child()
        return _plain(child.load()) if child is not None and self.kind() == "arch" else None

    def graph(self) -> Dict[str, Any]:
        return nnvm_graph(self.document()) if self.kind() == "arch" else {}

    def tensors(self) -> List[TvmTensor]:
        child = self.child()
        if child is None or self.kind() != "params":
            return []
        child.load()
        return [TvmTensor(node.value) for node in child.value.get("tensors", []) if node.is_complete()]

    def regions(self) -> List[Dict[str, Any]]:
        value, size = self._value(), self._size()
        start = value.get("data_offset", 0)
        regions = []
        if value.get("header") == "valid":
            regions.append(dict(kind="known", name="imgdnn_header", offset=0, length=HEADER_LENGTH, evidence=EVIDENCE_HEADER))
        if size > start:
            kind = self.kind()
            if kind in EVIDENCE_BODY:
                regions.append(dict(kind=f"embedded:{'json' if kind == 'arch' else 'tvm'}", name=f"imgdnn_{kind}",
                                    offset=start, length=size - start, evidence=EVIDENCE_BODY[kind]))  # fmt: skip
            else:
                regions.append(dict(kind="opaque", name="imgdnn_data", offset=start, length=size - start,
                                    evidence="body not recognised: only the IMGDNN header is known"))  # fmt: skip
        return regions

    def coverage(self) -> Dict[str, Any]:
        return coverage(self.regions())

    def problems(self) -> List[str]:
        value, out = self._value(), []
        if value.get("header") == "invalid":
            out.append("the file starts with IMGDNN but not with the 13-byte IR header")
        version = value.get("version")
        if version and (version["major"], version["minor"]) != SDK_VERSION:
            out.append(f"IR version {self.version()}: the known SDK (1.7) accepts only 1.7")
        if self.kind() == "unknown":
            out.append("the body after the header is neither NNVM JSON nor TVM parameters")
        child = self.child()
        if child is not None and not child.is_complete():
            out.append("the nested body is not completely parsed (cut file?)")
        return out
