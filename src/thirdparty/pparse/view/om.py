#!/usr/bin/env python3
"""Huawei Ascend OM models: header, partitions, weights, graph, metadata and file map. See FORMAT-om.md."""

from __future__ import annotations

import logging
import math
import struct
from typing import Any, Dict, Iterator, List, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.om.meta import DTYPES, FORMATS, HEADER_SIZE, INOUT_KINDS, INOUT_TENSOR, PICO_HEADER, RUNTIME_DTYPES, Partition
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View

CONST_TYPES = ("Const", "Constant", "QuantizedConst")
TENSOR_PAD = 32  # GE tensor sizes are the element bytes plus 32 (E3: every Const of 3 ATC samples)
QUANT_OFFSETS = {"scalereq": "scaledreq_offset", "offsetw": "offsetw_offset", "offsetd": "offsetd_offset", "offsetdnext": "offsetdnext_offset"}
MAX_SVP_ITEMS = 1 << 20
MAX_SVP_DEPTH = 8


def _value(value: Any) -> Any:
    try:
        while isinstance(value, pparse.Node):
            value = value.value
    except pparse.EndOfDataException:
        return None
    return value


def _msg(value: Any) -> dict:
    value = _value(value)
    return value if isinstance(value, dict) else {}


def _flat(value: Any) -> list:
    """A repeated field as one list (packed fields arrive as a list inside the list)."""
    value = _value(value)
    if value is None:
        return []
    out: list = []
    for item in value if isinstance(value, (list, tuple)) else [value]:
        item = _value(item)
        out.extend(_flat(item)) if isinstance(item, (list, tuple)) else out.append(item)
    return out


def _text(value: Any) -> Any:
    return bytes(value).decode("utf-8", "replace") if isinstance(value, (bytes, bytearray, memoryview)) else value


def _enum_index(key: str) -> Optional[int]:
    """``\\0`` + base-127 digits (byte - 1, least significant first) -> index into ``attr_name_enum`` (E3, FORMAT-om.md)."""
    if not key.startswith("\0") or len(key) < 2:
        return None
    index = 0
    for place, char in enumerate(key[1:]):
        digit = ord(char) - 1
        if not 0 <= digit < 127:
            return None
        index += digit * 127**place
    return index


class Enums:
    """The attribute name and value tables of models written with ``attr_name_enum`` (ATC 7.x)."""

    def __init__(self, attrs: Dict[str, Any]) -> None:
        self.names = [_text(item) for item in _flat(_msg(attrs.get("attr_name_enum", {}).get("list")).get("s"))]
        self.values = [_text(item) for item in _flat(_msg(attrs.get("attr_value_enum", {}).get("list")).get("s"))]
        self.strings = [bool(item) for item in _flat(_msg(attrs.get("attrs_use_string_value", {}).get("list")).get("b"))]

    def name(self, key: str) -> Tuple[str, Optional[int]]:
        index = _enum_index(key)
        if index is not None and index < len(self.names):
            return self.names[index], index
        return key, None

    def string(self, index: Optional[int], value: Any) -> Any:
        """An integer that stands for an ``attr_value_enum`` string."""
        if index is None or index >= len(self.strings) or not self.strings[index]:
            return value
        pick = lambda i: self.values[i] if isinstance(i, int) and 0 <= i < len(self.values) else i  # noqa: E731
        return [pick(i) for i in value] if isinstance(value, list) else pick(value)


def _attr_value(attr: dict) -> Any:
    """A plain value for one ``AttrDef``; tensors, graphs and nested attributes are summarised."""
    for key in ("s", "i", "f", "b", "dt", "bt"):
        if key in attr:
            value = _value(attr[key])
            return _text(value) if key == "s" else (f"<{len(value)} bytes>" if key == "bt" else value)
    if "list" in attr:
        found = _msg(attr["list"])
        for key in ("s", "i", "f", "b", "dt"):
            if key in found:
                return [_text(item) for item in _flat(found[key])]
        for key in ("td", "t", "g", "na", "bt"):
            if key in found:
                return f"<list of {len(_flat(found[key]))} {key}>"
        return []
    if "list_list_int" in attr:
        return [_flat(_msg(item).get("list_i")) for item in _flat(_msg(attr["list_list_int"]).get("list_list_i"))]
    if "t" in attr:
        return "<tensor>"
    if "td" in attr:
        return "<tensor desc>"
    if "g" in attr:
        return f"<graph {_text(_value(_msg(attr['g']).get('name')))}>"
    if "func" in attr:
        return f"<attributes {_text(_value(_msg(attr['func']).get('name')))}>"
    return None


def _shape(desc: dict) -> List[int]:
    return [int(dim) for dim in _flat(_msg(desc.get("shape")).get("dim"))]


class Tensor(pparse.Tensor):
    """One Const tensor of an OM model; data is read from the file on demand."""

    def __init__(self, record: Dict[str, Any], window: SourceWindow) -> None:
        self.record = record
        self._window = window

    def get_type(self) -> str:
        return self.record["type"]

    def get_shape(self) -> List[int]:
        return list(self.record["shape"])

    def get_data_bytes(self) -> bytes:
        record = self.record
        if record.get("data") is not None:
            return record["data"]
        if record["offset"] is None or record["nbytes"] is None:
            raise pparse.UnsupportedFormatException(f"tensor {record['name']} has no data in this file")
        data = self._window.read(self._window.start + record["offset"], record["nbytes"])
        if len(data) < record["nbytes"]:
            raise pparse.EndOfDataException(f"tensor {record['name']} is cut short")
        return data

    def as_numpy(self) -> Any:
        import numpy

        if self.record.get("packed"):
            raise pparse.UnsupportedFormatException(f"tensor {self.record['name']} is stored in the device layout {self.record['layout']}")
        dtype = self.STTYPE_NP_MAP.get(self.get_type())
        if dtype is None:
            raise pparse.UnsupportedFormatException(f"no numpy type for {self.get_type()}")
        return numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype(dtype).newbyteorder("<")).reshape(self.get_shape())

    def as_array(self) -> Any:
        return self.as_numpy().tolist()


class Om(View):
    """Huawei OM model containers (``IMOD``) and DaVinci SVP models (``PICO``)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.om"
    RESULT_KEY = "om"
    DEFAULT_NAME = "unnamed.om"

    def open_fpath(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None, header_only: bool = False) -> "Om":
        # header_only is accepted for compatibility; the OM parser always parses the partition table.
        return super().open_fpath(fpath, recursion=recursion)

    def from_bytesio(
        self, bytes_io: Any, fname: str = "unnamed.om", recursion: Optional[pparse.RecursionControl] = None, header_only: bool = False
    ) -> "Om":
        return super().from_bytesio(bytes_io, fname=fname, recursion=recursion)

    # ----- structure -----
    def _root(self) -> dict:
        return self.root_node().value

    def kind(self) -> Optional[str]:
        return self._root().get("kind")

    def header(self) -> Dict[str, Any]:
        return dict(self._root().get("header", {}))

    def partitions(self) -> List[Dict[str, Any]]:
        out = []
        for node in self._root().get("partitions", []):
            entry = {key: value for key, value in node.value.items() if key not in ("protobuf", "cursor")}
            out.append(entry)
        return out

    def _partition(self, kind: int) -> Optional[dict]:
        for node in self._root().get("partitions", []):
            if node.value["type"] == kind:
                return node.value
        return None

    def _message(self, kind: int) -> dict:
        entry = self._partition(kind)
        return _msg(entry.get("protobuf")) if entry else {}

    def model(self) -> dict:
        """The ``ge.proto.ModelDef`` of ``MODEL_DEF`` (``{}`` when absent)."""
        return self._message(Partition.MODELDEF)

    def _enums(self) -> Enums:
        if not hasattr(self, "_enum_cache"):
            raw = {_text(_value(_msg(a).get("key"))): _msg(_msg(a).get("value")) for a in _flat(self.model().get("attr"))}
            self._enum_cache = Enums(raw)
        return self._enum_cache

    def attributes(self, message: dict) -> Dict[str, Any]:
        """The ``attr`` map of a message as plain values, names and string values decoded through the enum tables."""
        enums = self._enums()
        out: Dict[str, Any] = {}
        for item in _flat(message.get("attr")):
            item = _msg(item)
            name, index = enums.name(_text(_value(item.get("key"))) or "")
            out[name] = enums.string(index, _attr_value(_msg(item.get("value"))))
        return out

    def _graphs(self) -> List[dict]:
        graphs = [_msg(graph) for graph in _flat(self.model().get("graph"))]
        if self.header().get("version", 0) < 0x20000000:
            extra = self._message(Partition.TASKDEF)  # a GraphOp subgraph in HiAI 1.0 files
            if extra:
                graphs.append(extra)
        return graphs

    # ----- metadata -----
    def metadata(self) -> Dict[str, Any]:
        root = self._root()
        if root.get("kind") == "PICO":
            info = dict(format="DaVinci OM SVP", header=dict(root["header"]))
            info.update({key: value for key, value in self._svp().items() if key in ("name", "batch_num", "version")})
            return info
        header = self.header()
        info: Dict[str, Any] = dict(format="OM", header={key: value for key, value in header.items() if key != "magic"})
        model = self.model()
        info["name"] = _text(_value(model.get("name")))
        info["ir_version"] = _value(model.get("version"))
        info["custom_version"] = _text(_value(model.get("custom_version")))
        attributes = self.attributes(model)
        info["attributes"] = {key: value for key, value in attributes.items() if key not in ("attr_name_enum", "attr_value_enum", "attrs_use_string_value")}
        for key in ("atc_version", "atc_cmdline", "soc_version", "framework_type", "opp_version", "target_type", "core_type", "arch_type"):
            if key in attributes:
                info[key] = attributes[key]
        devices = self._partition(Partition.DEVICE_CONFIG)
        if devices:
            info["devices"] = list(devices.get("devices", []))
        kernels = self._partition(Partition.TBE_KERNELS)
        if kernels:
            info["kernels"] = [item["name"] for item in kernels.get("kernels", [])]
        inout = self.inout_info()
        if inout.get("records"):
            info["io"] = {record["kind"]: record.get("tensors") for record in inout["records"]}
        tasks = self._message(Partition.TASKDEF) if header.get("version", 0) >= 0x20000000 else {}
        if tasks:
            info["tasks"] = len(_flat(tasks.get("task")))
            for key in ("memory_size", "stream_num", "event_num", "weight_size", "batch_num"):
                if key in tasks:
                    info.setdefault("task_info", {})[key] = _value(tasks[key])
        return info

    def problems(self) -> List[str]:
        found = list(self._root().get("problems", []))
        window = SourceWindow(self._extraction)
        size = window.remaining(window.start)
        ends = [node.value["offset"] + node.value["size"] for node in self._root().get("partitions", [])]
        if size is not None and ends and max(ends) > size:
            found.append("the partitions run past the end of the file: it is cut short")
        for node in self._root().get("partitions", []):
            found += node.value.get("problems", [])
        return found + self._tensor_table()[1]

    def inout_info(self) -> Dict[str, Any]:
        """``MODEL_INOUT_INFO``: input and output tensor descriptions (layout E4, see FORMAT-om.md)."""
        entry = self._partition(8)
        if not entry:
            return {}
        window = SourceWindow(self._extraction)
        data = window.read(window.start + entry["offset"], entry["size"])
        found: Dict[str, Any] = dict(records=[], parsed=0, problems=[])
        at = 0
        while at + 8 <= len(data):
            kind, length = struct.unpack_from("<II", data, at)
            body = data[at + 8 : at + 8 + length]
            if len(body) < length:
                found["problems"].append(f"record at {at} runs past the partition")
                break
            record: Dict[str, Any] = dict(kind=INOUT_KINDS.get(kind, kind), offset=entry["offset"] + at, length=8 + length)
            if kind in INOUT_KINDS:
                tensors = self._inout_tensors(body)
                if tensors is None:
                    found["problems"].append(f"record at {at} does not hold tensor descriptions")
                    break
                record["tensors"] = tensors
            found["records"].append(record)
            at += 8 + length
            found["parsed"] = at
        return found

    @staticmethod
    def _inout_tensors(body: bytes) -> Optional[List[Dict[str, Any]]]:
        if len(body) < 4:
            return None
        count = struct.unpack_from("<I", body, 0)[0]
        if count * INOUT_TENSOR > len(body) - 4:
            return None
        tensors, at = [], 4
        for _ in range(count):
            if at + INOUT_TENSOR > len(body):
                return None
            size, fmt, code, name_len, dims_len, dims2_len, range_len = struct.unpack_from("<QIIIIII", body, at)
            at += INOUT_TENSOR
            if at + name_len + dims_len + dims2_len + range_len > len(body) or dims_len % 8 or dims2_len % 8:
                return None
            name = body[at : at + name_len].decode("utf-8", "replace")
            at += name_len
            dims = list(struct.unpack_from(f"<{dims_len // 8}q", body, at))
            at += dims_len
            dims2 = list(struct.unpack_from(f"<{dims2_len // 8}q", body, at))
            at += dims2_len + range_len
            dname, dtype, width = RUNTIME_DTYPES.get(code, (f"DT_{code}", None, None))
            tensors.append(dict(name=name, size=size, format=FORMATS.get(fmt, fmt), dtype=dtype or dname, shape=dims, shape_v2=dims2, shape_range_bytes=range_len))
        return tensors if at == len(body) else None

    # ----- tensors -----
    def _weights(self) -> Tuple[Optional[int], int]:
        entry = self._partition(Partition.WEIGHTDEF)
        return (entry["offset"], entry["size"]) if entry else (None, 0)

    def _tensor_table(self) -> Tuple[List[Dict[str, Any]], List[str]]:
        if hasattr(self, "_tensor_cache"):
            return self._tensor_cache
        base, size = self._weights()
        records: List[Dict[str, Any]] = []
        problems: List[str] = []
        located: Dict[str, Tuple[int, dict]] = {}  # Const name -> data_offset from a consumer's input_desc
        for graph in self._graphs():
            ops = [_msg(op) for op in _flat(graph.get("op"))]
            consts = {_text(_value(op.get("name"))) for op in ops if _value(op.get("type")) in CONST_TYPES}
            for op in ops:
                descs = [_msg(desc) for desc in _flat(op.get("input_desc"))]
                for position, name in enumerate(_flat(op.get("input"))):
                    source = (_text(name) or "").rpartition(":")[0]
                    if source in consts and position < len(descs) and "data_offset" in descs[position]:
                        offset = _value(descs[position]["data_offset"])
                        if source in located and located[source][0] != offset:
                            problems.append(f"consumers of {source} disagree on its data offset")
                        located.setdefault(source, (offset, descs[position]))
            for op in ops:
                if _value(op.get("type")) not in CONST_TYPES:
                    continue
                name = _text(_value(op.get("name")))
                outputs = [_msg(desc) for desc in _flat(op.get("output_desc"))]
                value = _msg(self.attributes_raw(op).get("value"))
                tensor = _msg(value.get("t"))
                desc = _msg(tensor.get("desc")) or (located.get(name, (None, {}))[1]) or (outputs[0] if outputs else {})
                code = _value(desc.get("dtype")) or 0
                dname, dtype, width = DTYPES.get(code, (f"DT_{code}", None, None))
                shape = _shape(desc)
                count = math.prod(shape) if shape else 1
                nbytes = count * width if width else None
                record: Dict[str, Any] = dict(
                    name=name, type=dtype or dname, ge_dtype=dname, shape=shape, layout=_text(_value(desc.get("layout"))),
                    elem_count=count, offset=None, nbytes=nbytes, declared_size=None, data=None, source=None,
                )
                origin = self.attributes(desc)
                if "origin_shape" in origin or "origin_format" in origin:
                    record.update(origin_shape=origin.get("origin_shape"), origin_format=origin.get("origin_format"))
                inline = _value(tensor.get("data"))
                relative = None
                if inline:
                    record.update(data=bytes(inline), source="inline", declared_size=len(inline))
                elif tensor:
                    merged = self.attributes(desc).get("merged_offset")
                    relative = merged if isinstance(merged, int) else _value(desc.get("data_offset"))
                    stored = _value(desc.get("weight_size"))
                    record.update(declared_size=stored, source="value attribute")
                    if isinstance(stored, int) and stored != nbytes:
                        # HiAI keeps the logical shape in the desc and stores the device layout: weight_size is the stored length
                        record.update(nbytes=stored, packed=True)
                        nbytes = stored
                elif name in located:
                    relative = located[name][0]
                    declared = _value(desc.get("size"))
                    record.update(declared_size=declared, source="consumer input_desc")
                if relative is not None:
                    length = nbytes if nbytes is not None else record["declared_size"]
                    if base is None:
                        problems.append(f"tensor {name} points into weights, but the file has no WEIGHTS_DATA partition")
                    elif not isinstance(relative, int) or relative < 0 or length is None or relative + length > size:
                        problems.append(f"tensor {name} at weights offset {relative} with {length} bytes is outside the weights")
                    else:
                        record.update(offset=base + relative, weights_offset=relative, nbytes=length)
                records.append(record)
        self._tensor_cache = (records, problems)
        return self._tensor_cache

    def quant_params(self) -> List[Dict[str, Any]]:
        """Quantization parameters a ``quantize_factor`` attribute copies from the weights (HiAI): ``X_value`` bytes at ``X_offset``.

        ``matches`` says whether the weights hold the same bytes (E3 when true).
        """
        if hasattr(self, "_quant_cache"):
            return self._quant_cache
        base, size = self._weights()
        window = SourceWindow(self._extraction)
        found: List[Dict[str, Any]] = []
        for graph in self._graphs():
            for op in (_msg(op) for op in _flat(graph.get("op"))):
                factor = _msg(_msg(self.attributes_raw(op).get("quantize_factor")).get("func"))
                pending = [("quantize_factor", factor)]
                while pending and base is not None:
                    path, named = pending.pop()
                    attrs = {_text(_value(_msg(a).get("key"))): _msg(_msg(a).get("value")) for a in _flat(named.get("attr"))}
                    for key, attr in attrs.items():
                        if "func" in attr:
                            pending.append((f"{path}.{key}", _msg(attr["func"])))
                            continue
                        raw = _value(attr.get("bt"))
                        partner = attrs.get(QUANT_OFFSETS.get(key, key[: -len("_value")] + "_offset" if key.endswith("_value") else ""), {})
                        relative = _value(partner.get("i"))
                        if not raw or not isinstance(relative, int) or relative < 0 or relative + len(raw) > size:
                            continue
                        stored = window.read(window.start + base + relative, len(raw))
                        found.append(
                            dict(op=_text(_value(op.get("name"))), name=f"{path}.{key}", offset=base + relative, length=len(raw), matches=stored == bytes(raw))
                        )
        self._quant_cache = found
        return found

    def attributes_raw(self, message: dict) -> Dict[str, Any]:
        """The ``attr`` map with the raw ``AttrDef`` messages (names decoded)."""
        enums = self._enums()
        return {enums.name(_text(_value(_msg(a).get("key"))) or "")[0]: _msg(a).get("value") for a in _flat(message.get("attr"))}

    def tensor_records(self) -> List[Dict[str, Any]]:
        return [{key: value for key, value in record.items() if key != "data"} for record in self._tensor_table()[0]]

    def tensor_names(self) -> List[str]:
        return [record["name"] for record in self._tensor_table()[0]]

    def tensor(self, name: str) -> Tensor:
        for record in self._tensor_table()[0]:
            if record["name"] == name:
                return Tensor(record, SourceWindow(self._extraction))
        raise KeyError(name)

    def tensors(self) -> Iterator[Tensor]:
        window = SourceWindow(self._extraction)
        for record in self._tensor_table()[0]:
            yield Tensor(record, window)

    # ----- graph -----
    def graph(self) -> Dict[str, Any]:
        if self.kind() == "PICO":
            return self._svp_graph()
        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        errors: List[str] = []
        inputs: List[str] = []
        outputs: List[str] = []
        tensors = set(self.tensor_names())
        for number, graph in enumerate(self._graphs()):
            ops = [_msg(op) for op in _flat(graph.get("op"))]
            producer: Dict[str, int] = {}
            first = len(nodes)
            for op in ops:
                kind = _text(_value(op.get("type")))
                if kind in CONST_TYPES:
                    continue
                index = len(nodes)
                name = _text(_value(op.get("name")))
                descs = [_msg(desc) for desc in _flat(op.get("output_desc"))]
                produced = [f"{name}:{i}" for i in range(len(descs))]
                for tensor in produced:
                    producer[tensor] = index
                data, control = [], []
                for item in _flat(op.get("input")):
                    item = _text(item) or ""
                    if not item:
                        continue
                    (control if item.endswith(":-1") else data).append(item)
                attributes = self.attributes(op)
                nodes.append(
                    dict(
                        index=index, graph=number, graph_name=_text(_value(graph.get("name"))), name=name, op_type=kind,
                        id=_value(op.get("id")), inputs=data, control=[item.rpartition(":")[0] for item in control], outputs=produced,
                        attributes=attributes, output_shapes=[_shape(desc) for desc in descs],
                        output_types=[DTYPES.get(_value(desc.get("dtype")) or 0, ("?", None, None))[0] for desc in descs],
                        subgraphs=[_text(item) for item in _flat(op.get("subgraph_name"))],
                    )
                )
            names = {node["name"]: node["index"] for node in nodes[first:]}
            for node in nodes[first:]:
                for tensor in node["inputs"]:
                    source = tensor.rpartition(":")[0]
                    if tensor in producer:
                        edges.append(dict(producer=producer[tensor], tensor=tensor, consumer=node["index"]))
                    elif source not in tensors:
                        errors.append(f"tensor {tensor} of node {node['index']} has no source")
                for source in node["control"]:
                    if source in names:
                        edges.append(dict(producer=names[source], tensor=None, consumer=node["index"], control=True))
                    else:
                        errors.append(f"control input {source} of node {node['index']} is not a node")
            if number == 0:
                inputs = [_text(item) for item in _flat(graph.get("input"))] or [f"{n['name']}:0" for n in nodes[first:] if n["op_type"] == "Data"]
                outputs = [_text(item) for item in _flat(graph.get("output"))] or [i for n in nodes[first:] if n["op_type"] == "NetOutput" for i in n["inputs"]]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, initializers=sorted(tensors), errors=errors)

    # ----- PICO (SVP) -----
    @staticmethod
    def _svp_items(data: bytes) -> Tuple[List[Tuple[int, Any, int]], int]:
        """``([(tag, value, offset)], end)`` of a TLV run: u16 tag, value width from ``tag >> 13`` (Netron om.js).

        ``end`` is where the last whole record ends; the walk stops at the first record that does not fit.
        """
        items: List[Tuple[int, Any, int]] = []
        at = end = 0
        while at + 2 <= len(data) and len(items) < MAX_SVP_ITEMS:
            tag = struct.unpack_from("<H", data, at)[0]
            width, start = tag >> 13, at
            at += 2
            if width in (1, 2, 3):
                size = {1: 1, 2: 2, 3: 4}[width]
                if at + size > len(data):
                    break
                value: Any = int.from_bytes(data[at : at + size], "little", signed=width == 1)
                at += size
            elif width in (4, 5, 6):
                size = {4: 1, 5: 2, 6: 4}[width]
                length = int.from_bytes(data[at : at + size], "little", signed=width == 4)
                at += size
                if at > len(data) or length < 0 or at + length > len(data):
                    break
                value = data[at : at + length]
                at += length
            else:
                break
            items.append((tag, value, start))
            end = at
        return items, end

    def _svp(self) -> Dict[str, Any]:
        if hasattr(self, "_svp_cache"):
            return self._svp_cache
        header = self._root()["header"]
        window = SourceWindow(self._extraction)
        start = header["param_offset"] + header["param_size"]
        data = window.read(window.start + start, max(0, header["tfm_offset"] - start))
        found: Dict[str, Any] = dict(offset=start, length=len(data), graphs=[], ops=[])
        items, found["parsed"] = self._svp_items(data)
        text = lambda raw: bytes(raw).split(b"\0", 1)[0].decode("utf-8", "replace").strip() if isinstance(raw, (bytes, bytearray)) else raw  # noqa: E731
        for tag, value, _ in items:
            low = tag & 0x1FFF
            if tag == 0x800D:
                found["name"] = text(value)
            elif tag == 0x600A:
                found["batch_num"] = value
            elif low == 0x0040 and isinstance(value, bytes):
                graph: Dict[str, Any] = dict(inputs=[], outputs=[])
                for sub, inner, _ in self._svp_items(value)[0]:
                    if sub & 0x1FFF == 0x0041:
                        graph["id"] = inner
                    elif sub & 0x1FFF in (0x0050, 0x0060) and isinstance(inner, bytes):
                        fields = {f & 0x1FFF: v for f, v, _ in self._svp_items(inner)[0]}
                        name = text(fields.get(0x0058 if sub & 0x1FFF == 0x0050 else 0x0066))
                        graph["inputs" if sub & 0x1FFF == 0x0050 else "outputs"].append(name)
                found["graphs"].append(graph)
            elif low == 0x0111 and isinstance(value, bytes):
                op: Dict[str, Any] = dict(inputs=[])
                for sub, inner, _ in self._svp_items(value)[0]:
                    field = sub & 0x1FFF
                    if field == 0x0114:
                        op["name"] = text(inner)
                    elif field == 0x0112:
                        op["id"] = inner
                    elif field == 0x0152:
                        op["type"] = text(inner)
                    elif field == 0x013C:
                        op["inputs"] = [item for item in text(inner).split(",") if item]
                    elif field == 0x014B:
                        op["seg_id"] = inner
                    elif field == 0x015B:
                        op["output_index"] = inner
                found["ops"].append(op)
        found["version"] = "debug" if found["ops"] else "release"
        self._svp_cache = found
        return found

    def _svp_graph(self) -> Dict[str, Any]:
        svp = self._svp()
        nodes, edges, errors = [], [], []
        producer: Dict[str, int] = {}
        for op in svp["ops"]:
            index = len(nodes)
            nodes.append(dict(index=index, graph=op.get("seg_id"), name=op.get("name"), op_type=op.get("type"), id=op.get("id"), inputs=op["inputs"], outputs=[], attributes={}))
            producer.setdefault(op.get("name"), index)
        for node in nodes:
            for tensor in node["inputs"]:
                source = tensor.rpartition(":")[0] or tensor
                if source in producer:
                    edges.append(dict(producer=producer[source], tensor=tensor, consumer=node["index"]))
        inputs = [name for graph in svp["graphs"] for name in graph["inputs"]]
        outputs = [name for graph in svp["graphs"] for name in graph["outputs"]]
        return dict(nodes=nodes, edges=edges, inputs=inputs, outputs=outputs, initializers=[], errors=errors)

    # ----- file map -----
    def regions(self) -> List[Dict[str, Any]]:
        """The file map: every byte of the file in one region (interim ``pparse-regions`` shape)."""
        root = self._root()
        window = SourceWindow(self._extraction)
        _, base, size = source_window(self._extraction)
        if size is None:
            raise pparse.EndOfDataException("file size is not known yet")
        pieces: List[Dict[str, Any]] = []
        if root.get("kind") == "PICO":
            header = root["header"]
            pieces.append(dict(kind="structure", name="svp header", offset=0, length=PICO_HEADER, evidence="E3: header sizes agree with the file"))
            pieces.append(dict(kind="opaque", name="svp parameters", offset=header["param_offset"], length=header["param_size"], evidence="E3: header param_offset/param_size"))
            svp = self._svp()
            pieces.append(dict(kind="structure", name="svp model (TLV)", offset=svp["offset"], length=svp["parsed"], evidence="E3: TLV records tile the region"))
            if header["tfm_size"]:
                pieces.append(dict(kind="opaque", name="svp tfm", offset=header["tfm_offset"], length=header["tfm_size"], evidence="E3: header tfm_offset/tfm_size"))
            return fbs.file_map(window, [], extra=[p for p in pieces if p["length"]], head=0)
        header = root.get("header", {})
        pieces.append(dict(kind="structure", name="file header", offset=0, length=HEADER_SIZE, evidence="E5: ModelFileHeader, types.h"))
        if "table_offset" in root:
            pieces.append(dict(kind="structure", name="partition table", offset=root["table_offset"], length=root["table_size"], evidence=root["table_evidence"]))
        for node in root.get("partitions", []):
            entry = node.value
            name, offset, length = entry["name"], entry["offset"], entry["size"]
            if not length:
                continue
            if header.get("is_encrypt"):
                pieces.append(dict(kind="encrypted", name=name, offset=offset, length=length, evidence="E2: is_encrypt is set in the header"))
            elif "protobuf" in entry:
                pieces.append(dict(kind="structure", name=f"{name} ({entry['message'].lstrip('.')})", offset=offset, length=length, evidence="E5: the schema parses the whole partition"))
            elif entry["type"] == Partition.TBE_KERNELS:
                cursor = offset
                for kernel in entry.get("kernels", []):
                    pieces.append(dict(kind="structure", name="kernel record header", offset=cursor, length=kernel["offset"] - cursor, evidence="E4: kernel records tile the partition"))
                    pieces.append(dict(kind="embedded", name=f"kernel {kernel['name']}", offset=kernel["offset"], length=kernel["size"], evidence="E4: kernel records tile the partition"))
                    cursor = kernel["offset"] + kernel["size"]
            elif entry["type"] == 8 and self.inout_info().get("parsed") == length:
                pieces.append(dict(kind="structure", name=name, offset=offset, length=length, evidence="E4: records tile the partition"))
            elif entry["type"] == Partition.DEVICE_CONFIG and not entry.get("problems"):
                pieces.append(dict(kind="structure", name=name, offset=offset, length=length, evidence="E3: device records tile the partition"))
            elif entry["type"] == Partition.WEIGHTDEF:
                for record in self._tensor_table()[0]:
                    if record["offset"] is not None and record["nbytes"]:
                        pieces.append(dict(kind="data", name=record["name"], offset=record["offset"], length=record["nbytes"], evidence="E3: Const offsets and sizes fit the weights without overlap"))
                for item in self.quant_params():
                    if item["matches"]:
                        pieces.append(dict(kind="data", name=f"{item['op']}.{item['name']}", offset=item["offset"], length=item["length"], evidence="E3: the bytes equal the attribute's copy"))
                # weights no tensor claims stay a hole: padding when one fill byte, else opaque (fbs.file_map)
            else:
                pieces.append(dict(kind="opaque", name=name, offset=offset, length=length, evidence="partition table"))
        return fbs.file_map(window, [], extra=[p for p in pieces if p["length"]], head=0)

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
