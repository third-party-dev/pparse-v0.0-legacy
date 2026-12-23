"""MediaPipe bundles (their TFLite models) and calculator graphs (binary or text, one output shape)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.tflite import TFLite

PORTS = (("input_stream", "inputs"), ("output_stream", "outputs"), ("input_side_packet", "side_inputs"), ("output_side_packet", "side_outputs"))


def _unwrap(value: Any) -> Any:
    while isinstance(value, pparse.Node):
        value = value.value
    return value


def plain(root: Any) -> Any:
    """A parsed message without nodes: fields by name. Text records become lists, as any field may repeat."""
    box: List[Any] = [None]
    work: List[Tuple[Any, Any, Any]] = [(root, box, 0)]
    while work:
        source, target, key = work.pop()
        value = _unwrap(source)
        if isinstance(value, dict):
            target[key] = copy = dict.fromkeys(value)
            work.extend((item, copy, name) for name, item in value.items())
        elif isinstance(value, (list, tuple)) and value and all(isinstance(r, dict) and {"name", "value", "kind"} <= r.keys() for r in value):
            grouped: Dict[str, List[Any]] = {}
            for record in value:
                items = grouped.setdefault(record["name"], [])
                items.append(None)
                work.append((record["value"], items, len(items) - 1))
            target[key] = grouped
        elif isinstance(value, (list, tuple)):
            target[key] = copy = [None] * len(value)
            work.extend((item, copy, index) for index, item in enumerate(value))
        else:
            target[key] = value
    return box[0]


def _all(message: Any, name: str) -> List[Any]:
    value = message.get(name) if isinstance(message, dict) else None
    return value if isinstance(value, list) else [] if value is None else [value]


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _one(message: Any, name: str, default: Any = None) -> Any:
    values = _all(message, name)
    return values[-1] if values else default


def split_port(text: str) -> Dict[str, Any]:
    """``name``, ``TAG:name`` or ``TAG:INDEX:name``."""
    parts = text.split(":")
    return dict(
        name=parts[-1], tag=parts[0] if len(parts) > 1 else "", index=int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else None
    )


class MediaPipe(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.mediapipe"
    RESULT_KEY = "mediapipe"
    DEFAULT_NAME = "model.task"

    @property
    def kind(self) -> Optional[str]:
        return self.root_node().value.get("kind")

    # ----- bundle -----
    def members(self) -> List[Dict[str, Any]]:
        return self.root_node().value.get("members", [])

    def member(self, name: str) -> pparse.Extraction:
        """The first member called ``name`` as an extraction (a slice of the bundle)."""
        found = next((item for item in self.members() if item["name"] == name), None)
        if found is None:
            raise KeyError(name)
        return self._extraction.children()[found["child"]]

    def member_bytes(self, name: str, limit: Optional[int] = None) -> bytes:
        window = SourceWindow(self.member(name))
        size = window.remaining(window.start) or 0
        return window.read(window.start, size if limit is None else min(size, limit))

    def models(self) -> List[str]:
        """Members that are TFLite flatbuffers, whatever their name."""
        return [item["name"] for item in self.members() if self.member_bytes(item["name"], 8)[4:] == b"TFL3"]

    def model(self, name: str) -> TFLite:
        child = self.member(name)
        view = TFLite(extraction=child, tolerant=self.tolerant)
        root = child.results().get(TFLite.RESULT_KEY)
        if root is None:
            factory = pparse.default_registry().parser(TFLite.PARSER_MODULE)
            root = factory(**view.parser_options("model.tflite"))(child, TFLite.RESULT_KEY).new_result_root()
        root.load()
        view._after_load()
        return view

    def message(self, name: str) -> "MediaPipe":
        """A graph, geometry or manifest member."""
        child = self.member(name)
        view = MediaPipe(tolerant=self.tolerant)
        view._extraction = child
        if self.RESULT_KEY not in child.results():
            pparse.default_registry().parser(self.PARSER_MODULE)()(child, self.RESULT_KEY).new_result_root()
        child.results()[self.RESULT_KEY].load()
        return view

    def tensors(self) -> List[Dict[str, Any]]:
        """Tensors of every model; ``offset`` is relative to the bundle."""
        records = []
        by_name = {item["name"]: item for item in reversed(self.members())}
        for name in self.models():
            for sub in self.model(name).subgraphs():
                for tensor in sub.tensors:
                    ref = tensor.data_ref()
                    offset = ref.get("offset") if ref["kind"] == "inline" else None
                    records.append(
                        dict(
                            model=name, subgraph=sub.index, name=tensor.name, type=tensor.get_type(), shape=tensor.get_shape(),
                            offset=None if offset is None else offset + by_name[name]["offset"], nbytes=ref.get("length"),
                        )
                    )
        return records

    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        found: Dict[str, Any] = dict(kind=self.kind, encoding=value.get("encoding"))
        if self.kind == "bundle":
            found["models"] = {name: self.model(name).description for name in self.models()}
            if any(item["name"] == "manifest.pb" for item in self.members()):
                found["manifest"] = self.message("manifest.pb").metadata().get("manifest")
        elif self.kind == "manifest":
            message = plain(value["message"])
            found["manifest"] = {key: _text(message[key]) for key in ("publisher", "bundle_id", "license") if key in message}
        elif self.kind == "graph":
            message = plain(value["message"])
            found.update({key: _text(_one(message, key)) for key in ("package", "type") if _all(message, key)})
        return found

    # ----- graph -----
    def config(self) -> Dict[str, Any]:
        """The message as plain values; in text form every field is a list."""
        return plain(self.root_node().value["message"]) if "message" in self.root_node().value else {}

    def graph(self) -> Dict[str, Any]:
        """Calculators and the streams and side packets that join them; for a bundle, the graph of each model."""
        if self.kind == "bundle":
            return dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[], subgraphs={n: self.model(n).graph() for n in self.models()})
        config = self.config() if self.kind == "graph" else {}
        errors: List[str] = []

        def ports(message: Any, name: str) -> List[Dict[str, Any]]:
            return [split_port(_text(item)) for item in _all(message, name)]

        nodes = []
        for index, item in enumerate(_all(config, "node")):
            node: Dict[str, Any] = dict(index=index, name=_text(_one(item, "name", "")), op_type=_text(_one(item, "calculator", "")))
            node.update({target: ports(item, source) for source, target in PORTS})
            back = {
                _text(_one(info, "tag_index", "")) for info in _all(item, "input_stream_info")
                if _one(info, "back_edge") in (True, 1, "true", "True", "t", "1")
            }  # fmt: skip
            counts: Dict[str, int] = {}
            for port in node["inputs"]:
                position = counts.get(port["tag"], 0) if port["index"] is None else port["index"]
                counts[port["tag"]] = position + 1
                keys = {f"{port['tag']}:{position}"} | ({port["tag"]} if position == 0 else set())
                port["back_edge"] = bool(back & keys)
            node["attributes"] = {key: item[key] for key in ("options", "node_options", "option_value") if _all(item, key)}
            nodes.append(node)

        graph: Dict[str, Any] = {target: ports(config, source) for source, target in PORTS}
        edges, supplied = [], set()
        for made, used, outer, kind in (("outputs", "inputs", "inputs", "stream"), ("side_outputs", "side_inputs", "side_inputs", "side_packet")):
            producers: Dict[str, Optional[int]] = {port["name"]: None for port in graph[outer]}
            for node in nodes:
                for port in node[made]:
                    if port["name"] in producers:
                        errors.append(f"{kind} {port['name']!r} has two producers")
                    producers[port["name"]] = node["index"]
            for node in nodes:
                for position, port in enumerate(node[used]):
                    if port["name"] not in producers and kind == "side_packet":
                        supplied.add(port["name"])  # legal: the application passes it when it starts the graph
                    elif port["name"] not in producers:
                        errors.append(f"node {node['index']}: {kind} {port['name']!r} has no producer")
                    elif producers[port["name"]] is not None:
                        edges.append(
                            dict(
                                producer=producers[port["name"]], tensor=port["name"], consumer=node["index"], consumer_port=position,
                                kind=kind, back_edge=port.get("back_edge", False),
                            )
                        )
            errors += [f"graph output {kind} {p['name']!r} has no producer" for p in graph[made] if p["name"] not in producers]
        return dict(nodes=nodes, edges=edges, errors=errors, subgraphs={}, undeclared_side_packets=sorted(supplied), **graph)

    # ----- file map -----
    def regions(self) -> List[Dict[str, Any]]:
        value = self.root_node().value
        if self.kind == "bundle":
            found = [dict(region) for region in value["regions"]]
            window = SourceWindow(self._extraction)
            size = window.remaining(window.start)
            end = found[-1]["offset"] + found[-1]["length"] if found else 0
            if size is not None and size > end:
                found.append(dict(kind="opaque", name="unparsed", offset=end, length=size - end, evidence="E0"))
            return found
        window = SourceWindow(self._extraction)
        name = "protobuf text" if value.get("encoding") == "text" else "protobuf message"
        return [dict(kind="structure", name=name, offset=0, length=window.remaining(window.start), evidence="E5")] if value else []

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
