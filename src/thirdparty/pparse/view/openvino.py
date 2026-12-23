"""OpenVINO IR: tensors from ``Const`` layers, the nested layer graph, ``.bin`` coverage and provenance."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

from thirdparty.pparse.lazy.openvino.state import plain
from thirdparty.pparse.view.base import View

# element_type -> (dtype name, bits per element; None: variable length)
DTYPES = {
    "boolean": ("BOOL", 8), "bf16": ("BF16", 16), "f16": ("F16", 16), "f32": ("F32", 32), "f64": ("F64", 64),
    "i4": ("I4", 4), "i8": ("I8", 8), "i16": ("I16", 16), "i32": ("I32", 32), "i64": ("I64", 64),
    "u1": ("U1", 1), "u2": ("U2", 2), "u3": ("U3", 3), "u4": ("U4", 4), "u6": ("U6", 6), "u8": ("U8", 8),
    "u16": ("U16", 16), "u32": ("U32", 32), "u64": ("U64", 64), "i2": ("I2", 2), "nf4": ("NF4", 4),
    "f4e2m1": ("F4_E2M1", 4), "f8e4m3": ("F8_E4M3", 8), "f8e5m2": ("F8_E5M2", 8), "f8e8m0": ("F8_E8M0", 8),
    "string": ("STRING", None),
}


class Element:
    """A plain element: tag, attributes and child elements (text is dropped)."""

    __slots__ = ("tag", "attrib", "children")

    def __init__(self, tag: str, attrib: Dict[str, str]) -> None:
        self.tag = tag
        self.attrib = attrib
        self.children: List[Element] = []

    def find(self, tag: str) -> Optional["Element"]:
        return next((child for child in self.children if child.tag == tag), None)

    def all(self, tag: str) -> List["Element"]:
        return [child for child in self.children if child.tag == tag]


def elements(node: Any) -> Element:
    """Convert a parsed XML element (and everything below it) without recursion."""

    def make(value: Dict[str, Any]) -> Element:
        attrib = {key: plain(item) for key, item in (plain(value.get("attrib")) or {}).items()}
        return Element(value["tag"], attrib)

    value = plain(node)
    root = make(value)
    work = [(root, value)]
    while work:
        element, value = work.pop()
        for item in plain(value.get("content")) or []:
            item = plain(item)
            if isinstance(item, dict) and "tag" in item:
                child = make(item)
                element.children.append(child)
                work.append((child, item))
    return root


def _int(text: Any) -> Optional[int]:
    try:
        return int(str(text).strip())
    except ValueError:
        return None


def _shape(text: Optional[str]) -> List[Optional[int]]:
    return [_int(dim) for dim in (text or "").split(",") if dim.strip()]


def _ports(layer: Element, side: str) -> List[Dict[str, Any]]:
    group = layer.find(side)
    return [
        dict(
            port=_int(port.attrib.get("id")),
            precision=port.attrib.get("precision"),
            names=port.attrib.get("names"),
            shape=[_int(dim.attrib.get("value")) if "value" in dim.attrib else None for dim in port.all("dim")],
        )
        for port in (group.all("port") if group else [])
    ]


class OpenVino(View):
    """Open the ``.xml``; ``bin`` (path or bytes) defaults to ``<stem>.bin`` beside a file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.openvino"
    RESULT_KEY = "openvino"
    DEFAULT_NAME = "model.xml"

    def __init__(self, bin: Any = None, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._bin = bin
        self._root: Optional[Element] = None
        self._dims: Dict[int, List[Optional[int]]] = {}

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        stem = os.path.splitext(fpath)[0]
        if self._bin is None and os.path.isfile(stem + ".bin"):
            self._bin = stem + ".bin"
        return super().open_fpath(fpath, recursion=recursion)

    def net(self) -> Optional[Element]:
        if self._root is None:
            value = self.root_node().value
            if "version" in value:
                self._root = elements(plain(value["xml"])["document"])
                self._fill_dims(self._root)
        return self._root

    def _fill_dims(self, root: Element) -> None:
        """``<dim>3</dim>`` carries its size as text, which ``elements`` drops: read it from the tree."""
        document = plain(plain(self.root_node().value["xml"])["document"])
        work = [(root, document)]
        while work:
            element, value = work.pop()
            items = [plain(item) for item in plain(value.get("content")) or []]
            if element.tag == "dim":
                element.attrib["value"] = "".join(item for item in items if isinstance(item, str)).strip()
            children = [item for item in items if isinstance(item, dict) and "tag" in item]
            work.extend(zip(element.children, children))

    def _networks(self) -> Iterator[Tuple[str, Element]]:
        """``(path prefix, element with <layers>/<edges>)``: the net and every nested body."""
        net = self.net()
        work = [("", net)] if net is not None else []
        while work:
            prefix, network = work.pop(0)
            yield prefix, network
            layers = network.find("layers")
            for layer in layers.all("layer") if layers else []:
                for child in layer.children:
                    if child.tag == "body" or child.tag.endswith("_body"):
                        name = layer.attrib.get("name") or layer.attrib.get("id")
                        work.append((f"{prefix}{name}/{child.tag}/", child))

    def metadata(self) -> Dict[str, Any]:
        net = self.net()
        if net is None:
            return {}
        info: Dict[str, Any] = {}
        for section in net.all("rt_info") + net.all("meta_data"):
            work = [("", section)]
            while work:
                prefix, element = work.pop(0)
                for child in element.children:
                    name = child.attrib.get("name", child.tag) if child.tag == "info" else child.tag
                    key = f"{prefix}{name}"
                    if "value" in child.attrib:
                        info[key] = child.attrib["value"]
                    work.append((key + "/", child))
        return dict(name=net.attrib.get("name"), ir_version=net.attrib.get("version"), rt_info=info)

    def weights_size(self) -> Optional[int]:
        if isinstance(self._bin, (bytes, bytearray)):
            return len(self._bin)
        return os.path.getsize(self._bin) if self._bin is not None else None

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        """The constant's bytes from the ``.bin``; ``None`` when absent or out of range."""
        size = self.weights_size()
        offset, length = tensor.get("offset"), tensor.get("nbytes")
        if size is None or offset is None or length is None or offset < 0 or length < 0 or offset + length > size:
            return None
        if isinstance(self._bin, (bytes, bytearray)):
            return bytes(self._bin[offset : offset + length])
        with open(self._bin, "rb") as handle:
            handle.seek(offset)
            return handle.read(length)

    def tensors(self) -> List[Dict[str, Any]]:
        records = []
        size = self.weights_size()
        for prefix, network in self._networks():
            layers = network.find("layers")
            for layer in layers.all("layer") if layers else []:
                data = layer.find("data")
                if layer.attrib.get("type") != "Const" or data is None:
                    continue
                dtype, bits = DTYPES.get(data.attrib.get("element_type"), (None, None))
                shape = _shape(data.attrib.get("shape"))
                offset, length = _int(data.attrib.get("offset")), _int(data.attrib.get("size"))
                record = dict(
                    name=prefix + (layer.attrib.get("name") or str(layer.attrib.get("id"))), type=dtype, shape=shape,
                    offset=offset, nbytes=length, data_file="bin", errors=[],
                )
                if bits is not None and length is not None and None not in shape:
                    count = 1
                    for dim in shape:
                        count *= dim
                    if (count * bits + 7) // 8 > length:
                        record["errors"].append("size is smaller than the shape needs")
                if size is not None and (offset is None or length is None or offset < 0 or offset + length > size):
                    record["errors"].append("extent outside the .bin")
                records.append(record)
        return records

    def regions(self) -> List[Dict[str, Any]]:
        """Bytes of the ``.bin`` no ``Const`` refers to."""
        size = self.weights_size()
        if size is None:
            names = [t["name"] for t in self.tensors()]
            return [dict(kind="missing", name="weights .bin", offset=0, length=None, evidence="referenced by Const layers")] if names else []
        spans = sorted((t["offset"], t["offset"] + t["nbytes"]) for t in self.tensors() if not t["errors"])
        regions, position = [], 0
        for start, end in [*spans, (size, size)]:
            if start > position:
                gap = self.tensor_data(dict(offset=position, nbytes=start - position)) if start - position <= 64 else None
                kind = "padding" if gap is not None and not any(gap) else "opaque"
                regions.append(
                    dict(kind=kind, name="unreferenced", offset=position, length=start - position, evidence="no Const extent", file="bin")
                )
            position = max(position, end)
        return regions

    def graph(self) -> Dict[str, Any]:
        graphs: Dict[str, Dict[str, Any]] = {}
        for prefix, network in self._networks():
            graph = dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[], subgraphs={})
            graphs[prefix] = graph
            layers, edges = network.find("layers"), network.find("edges")
            by_id: Dict[Optional[int], Dict[str, Any]] = {}
            for layer in layers.all("layer") if layers else []:
                index = _int(layer.attrib.get("id"))
                data = layer.find("data")
                node = dict(
                    index=index, name=layer.attrib.get("name"), op_type=layer.attrib.get("type"),
                    opset=layer.attrib.get("version"), inputs=_ports(layer, "input"), outputs=_ports(layer, "output"),
                    attributes=dict(data.attrib) if data else {},
                )
                for tag in ("port_map", "then_port_map", "else_port_map", "back_edges"):
                    mapping = layer.find(tag)
                    if mapping is not None:
                        node["attributes"][tag] = [dict(child.attrib, kind=child.tag) for child in mapping.children]
                if index in by_id:
                    graph["errors"].append(f"duplicate layer id {index}")
                by_id[index] = node
                graph["nodes"].append(node)
                if node["op_type"] == "Parameter":
                    graph["inputs"].append(index)
                elif node["op_type"] == "Result":
                    graph["outputs"].append(index)
            for edge in edges.all("edge") if edges else []:
                source, target = _int(edge.attrib.get("from-layer")), _int(edge.attrib.get("to-layer"))
                out_port, in_port = _int(edge.attrib.get("from-port")), _int(edge.attrib.get("to-port"))
                ok = (
                    source in by_id and target in by_id
                    and any(p["port"] == out_port for p in by_id[source]["outputs"])
                    and any(p["port"] == in_port for p in by_id[target]["inputs"])
                )
                if not ok:
                    graph["errors"].append(f"edge {source}:{out_port} -> {target}:{in_port} names a missing layer or port")
                    continue
                graph["edges"].append(
                    dict(producer=source, tensor=f"{source}:{out_port}", consumer=target, consumer_port=in_port)
                )
            if prefix:
                parent, layer_name, body = self._split(prefix)
                graphs[parent]["subgraphs"][f"{layer_name}/{body}"] = graph
        return graphs.get("", dict(nodes=[], edges=[], inputs=[], outputs=[], errors=[], subgraphs={}))

    def _split(self, prefix: str) -> Tuple[str, str, str]:
        """``a/then_body/b/body/`` -> (``a/then_body/``, ``b``, ``body``)."""
        head, body = prefix[:-1].rsplit("/", 1)
        for known, _network in self._networks():
            if known and head.startswith(known) and "/" not in head[len(known) :]:
                return known, head[len(known) :], body
        return "", head, body
