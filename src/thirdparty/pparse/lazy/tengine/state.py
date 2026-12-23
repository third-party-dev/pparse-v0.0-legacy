"""Tengine tm2: a header, a root table near the end, and offset-linked tables. One table per step.

All offsets in the file are from its start. Buffer data is never read here.
"""

from __future__ import annotations

import struct
from typing import Any, List

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

from .meta import OPS, PARAMS

MAX_SUBGRAPHS = 64
MAX_ITEMS = 1 << 20
MAX_STRING = 1 << 16
NO_BUFFER = 0xFFFFFFFF


class TengineState(pparse.State):
    """Base class of Tengine parser states."""


class Complete(TengineState, pparse.CompleteState):
    """Terminal state."""


def _take(ctx: Any, offset: int, length: int, what: str) -> bytes:
    window = SourceWindow(ctx.parser().source())
    data = window.read(window.start + offset, length)
    if len(data) < length:
        raise ctx.not_enough(length, len(data), what)
    return data


def _words(ctx: Any, offset: int, count: int, what: str, code: str = "I") -> list:
    return list(struct.unpack(f"<{count}{code}", _take(ctx, offset, 4 * count, what)))


def _vector(ctx: Any, offset: int, what: str, code: str = "I", limit: int = MAX_ITEMS, stride: int = 1) -> list:
    """``{u32 count, items}``; offset 0 means absent."""
    if not offset:
        return []
    count = _words(ctx, offset, 1, what)[0]
    if count > limit:
        raise pparse.UnsupportedFormatException(f"implausible {what} count {count}")
    return _words(ctx, offset + 4, count * stride, what, code)


def _string(ctx: Any, offset: int) -> str:
    if not offset:
        return ""
    size, data = _words(ctx, offset, 2, "Tengine string")
    if size > MAX_STRING:
        raise pparse.UnsupportedFormatException(f"implausible Tengine string length {size}")
    return _take(ctx, data, size, "Tengine string").split(b"\0")[0].decode("utf-8", "replace") if size else ""


def _struct_size(fields: tuple) -> int:
    at = 0
    for _, kind in fields:
        at = at + 1 if kind == "b" else ((at + 3) & ~3) + 4
    return (at + 3) & ~3


def _params(ctx: Any, op: int, offset: int, end: int) -> dict:
    """The parameter struct of ``op``. ``end`` is the operator table, which the writer places right after it.

    A block smaller than the current struct is an older revision: its leading fields are decoded. A larger block
    has an unknown layout and is returned as raw words.
    """
    found: dict = {}
    fields = PARAMS.get(op, ())
    if not offset or not fields:
        return found
    block = end - offset if 0 < end - offset <= 128 else None
    if block is not None and block > _struct_size(fields):
        return dict(raw_words=_words(ctx, offset, block // 4, "Tengine parameter", "i"))
    at = offset
    for field, kind in fields:
        start = at if kind == "b" else offset + ((at - offset + 3) & ~3)
        if block is not None and start + (1 if kind == "b" else 4) > offset + block:
            break
        if kind == "b":
            found[field] = bool(_take(ctx, at, 1, "Tengine parameter")[0])
            at += 1
            continue
        at = offset + ((at - offset + 3) & ~3)
        word = _words(ctx, at, 1, "Tengine parameter")[0]
        at += 4
        if kind == "i":
            found[field] = word - (1 << 32) if word >= 1 << 31 else word
        elif kind == "f":
            found[field] = struct.unpack("<f", word.to_bytes(4, "little"))[0]
        elif kind == "s":
            found[field] = _string(ctx, word)
        elif kind == "va":
            found[field] = _vector(ctx, word, "Tengine anchors", "f", 4096, stride=4)
        else:
            found[field] = _vector(ctx, word, "Tengine parameter vector", "f" if kind == "vf" else "i", 4096)
    return found


class Header(TengineState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        major, minor, compiled, pad, root = struct.unpack("<4HI", _take(ctx, 0, 12, "Tengine header"))
        if major != 2 or root < 12:
            raise pparse.UnsupportedFormatException(f"not a Tengine tm2 model (version {major}.{minor})")
        source, sub_format, subgraphs, name = _words(ctx, root, 4, "Tengine root table")
        offsets = _vector(ctx, subgraphs, "subgraph", limit=MAX_SUBGRAPHS)
        node._value.update(
            version=f"{major}.{minor}.{compiled}", source_format=source, sub_format=sub_format, root_offset=root,
            model_name=_string(ctx, name), subgraph_offsets=offsets, subgraphs=[],
        )
        ctx._next_state(Subgraph)
        return pparse.AGAIN


class Subgraph(TengineState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        value = node._value
        index = len(value["subgraphs"])
        if index == len(value["subgraph_offsets"]):
            # The root table is written last, so it marks the end of the model.
            ctx.seek(SourceWindow(ctx.parser().source()).start + value["root_offset"] + 16)
            ctx._next_state(Complete)
            return pparse.ASCEND
        offset = value["subgraph_offsets"][index]
        graph_id, graph_layout, model_layout, inputs, outputs, nodes, tensors, buffers, name, sub_info = _words(
            ctx, offset, 10, "Tengine subgraph"
        )
        value["subgraphs"].append(
            dict(
                id=graph_id, graph_layout=graph_layout, model_layout=model_layout, name=_string(ctx, name),
                inputs=_vector(ctx, inputs, "graph input"), outputs=_vector(ctx, outputs, "graph output"),
                sub_info_count=len(_vector(ctx, sub_info, "sub graph info")),
                pending=dict(
                    nodes=_vector(ctx, nodes, "node"), tensors=_vector(ctx, tensors, "tensor"),
                    buffers=_vector(ctx, buffers, "buffer"),
                ),
                nodes=[], tensors=[], buffers=[],
            )
        )
        ctx._next_state(Item)
        return pparse.AGAIN


class Item(TengineState):
    """One node, tensor or buffer table of the current subgraph."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        graph = node._value["subgraphs"][-1]
        for key, read in (("nodes", self._node), ("tensors", self._tensor), ("buffers", self._buffer)):
            pending: List[int] = graph["pending"][key]
            if len(graph[key]) < len(pending):
                graph[key].append(read(ctx, pending[len(graph[key])]))
                return pparse.AGAIN
        del graph["pending"]
        ctx._next_state(Subgraph)
        return pparse.AGAIN

    def _node(self, ctx: Any, offset: int) -> dict:
        node_id, inputs, outputs, operator, name, attrs = _words(ctx, offset, 6, "Tengine node")
        version, kind, params = _words(ctx, operator, 3, "Tengine operator")
        found = dict(
            id=node_id, name=_string(ctx, name), op=kind, op_type=OPS.get(kind, f"op_{kind}"), op_version=version,
            inputs=_vector(ctx, inputs, "node input"), outputs=_vector(ctx, outputs, "node output"),
            params=_params(ctx, kind, params, operator), offset=offset,
        )
        custom = {}
        for at in _vector(ctx, attrs, "attribute", limit=4096):
            key, value, _kind = _words(ctx, at, 3, "Tengine attribute")
            custom[_string(ctx, key)] = _string(ctx, value)
        if custom:
            found["attrs"] = custom
        return found

    def _tensor(self, ctx: Any, offset: int) -> dict:
        tensor_id, buffer_id, dims, name, quant, layout, kind, dtype = _words(ctx, offset, 8, "Tengine tensor")
        scales = []
        for at in _vector(ctx, quant, "quantization parameter", limit=1 << 16):
            zero_point, scale, width = struct.unpack("<ifi", _take(ctx, at, 12, "Tengine quantization"))
            scales.append(dict(zero_point=zero_point, scale=scale, width=width))
        return dict(
            id=tensor_id, buffer=None if buffer_id == NO_BUFFER else buffer_id, name=_string(ctx, name),
            shape=_vector(ctx, dims, "dimension", "i", 32), layout=layout, kind=kind, data_type=dtype, quant=scales,
        )

    def _buffer(self, ctx: Any, offset: int) -> dict:
        size, data = _words(ctx, offset, 2, "Tengine buffer")
        if size and data:
            _take(ctx, data + size - 1, 1, "Tengine buffer data")
        return dict(size=size, offset=data)
