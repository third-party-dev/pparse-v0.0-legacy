"""MessagePack parser states.

A step decodes one element header (with the body of a scalar, str or bin) and
reads everything it needs before changing anything, so it can simply run again
after ``EndOfDataException``. Nothing is allocated from a count or a length, and
nesting is handled by queueing child nodes, never by recursion.
"""

from __future__ import annotations

import struct
from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.msgpack import meta

# Type byte plus a 4-byte length and an ext type.
_MAX_HEADER = 6
# Longer elements are checked to be there before they are read in one call.
_CHECK_FIRST = 64 * 1024


def _need(ctx: pparse.NodeContext, length: int) -> None:
    """Check that ``length`` bytes are there by reading only the last one.

    A length comes from the data, so it must not size a read before this.
    """
    probe = ctx.reader()
    probe.skip(length - 1)
    if probe.tell() != ctx.tell() + length - 1 or not probe.peek(1):
        raise ctx.not_enough(length, probe.tell() - ctx.tell(), "MessagePack element")


def _header(ctx: pparse.NodeContext) -> meta.Header:
    """Peek the element header at the current position."""
    data = ctx.peek(_MAX_HEADER)
    try:
        head = meta.header(data)
    except ValueError as e:
        raise pparse.UnsupportedFormatException(str(e), offset=ctx.tell()) from None
    if head is None:
        needed = meta.FORMATS[data[0]].header_len if data else 1
        raise ctx.not_enough(needed, len(data), "MessagePack header")
    return head


def _scalar(first: int, kind: str, body: bytes) -> Any:
    if kind == "nil":
        return None
    if kind == "bool":
        return first == 0xC3
    if kind == "float":
        return struct.unpack(">f" if len(body) == 4 else ">d", body)[0]
    if not body:  # fixint
        return first - 0x100 if first >= 0xE0 else first
    return int.from_bytes(body, "big", signed=first >= 0xD0)


def _add(node: pparse.Node, value: Any) -> None:
    """Put the next decoded element into ``node``'s array, map or stream."""
    ctx = node.ctx()
    if ctx.kind != "map":
        node._value.append(value)
        return

    if ctx.remaining % 2 == 0:  # a key
        # A node cannot be a dict key, and a repeated key (or 1 and True) would
        # overwrite an entry: the map turns into a list of [key, value] lists.
        if not ctx.pairs and (isinstance(value, pparse.Node) or value in node._value):
            node._value = [[k, v] for k, v in node._value.items()]
            ctx.pairs = True
        if ctx.pairs:
            node._value.append([value])
        else:
            ctx.key = value
    elif ctx.pairs:
        node._value[-1].append(value)
    else:
        node._value[ctx.key] = value
        ctx.key = None


def _payload_node(node: pparse.Node, head: meta.Header, kind: str, queue: bool = False) -> pparse.Node:
    """A node over exactly the payload of the str or bin element at ``node``'s position."""
    reader = node.ctx().reader()
    reader.skip(head.header_len)
    return node.ctx().parser().new_node(
        node, state=MsgpackParsingPayload, reader=reader, length=head.body_len, queue=queue, kind=kind, size=head.body_len
    )


def _decode_element(node: pparse.Node) -> None:
    """Decode the element at ``node``'s position and add it to ``node``."""
    ctx = node.ctx()
    parser = ctx.parser()
    head = _header(ctx)

    if head.kind in ("array", "map"):
        # The child starts at its header, and moves this node past its end when done.
        child = parser.new_node(
            node,
            value=[] if head.kind == "array" else {},
            state=MsgpackParsingItems,
            queue=True,
            required=True,
            kind=head.kind,
            remaining=head.children,
        )
        child.ctx().skip(head.header_len)
        _add(node, child)
        return

    total = head.header_len + head.body_len
    if head.kind == "ext":
        _need(ctx, total)
        child = parser.new_node(node, value={}, state=MsgpackParsingExt, length=total, queue=True, kind="ext")
        ctx.skip(total)
        _add(node, child)
        return

    if total > _CHECK_FIRST:
        _need(ctx, total)
    if head.kind in ("str", "bin") and head.body_len > parser.defer_bytes:
        # Large payload: leave its node unloaded; `.value` reads it later.
        _need(ctx, total)
        value: Any = _payload_node(node, head, head.kind)
        ctx.skip(total)
        _add(node, value)
        return

    if total > _CHECK_FIRST:
        _need(ctx, total)
    data = ctx.peek_exact(total, "MessagePack element")
    body = data[head.header_len :]

    if head.kind == "bin":
        value = body
    elif head.kind == "str":
        try:
            value = body.decode("utf-8")
        except UnicodeDecodeError:
            # Not text after all: a node over the payload, with a bytes value.
            value = _payload_node(node, head, "str", queue=True)
    else:
        value = _scalar(data[0], head.kind, body)

    ctx.skip(total)
    _add(node, value)


class MsgpackParsingState(pparse.State):
    """Base class of MessagePack parser states."""


class MsgpackParsingStream(MsgpackParsingState):
    """Root: one top-level object per step, until the data ends between two objects."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # An empty file is not a complete stream: it may still be growing.
        if node._value and not ctx.peek(1):
            ctx._next_state(MsgpackParsingComplete)
            return pparse.ASCEND
        _decode_element(node)
        return pparse.AGAIN


class MsgpackParsingItems(MsgpackParsingState):
    """Array or map: one element per step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if not ctx.remaining:
            ctx.finish(node)
            ctx._next_state(MsgpackParsingComplete)
            return pparse.ASCEND
        _decode_element(node)
        ctx.remaining -= 1
        return pparse.AGAIN


class MsgpackParsingExt(MsgpackParsingState):
    """Ext node (header and payload): its type, and a child node over the payload."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        head = _header(ctx)
        ext_type = meta.ext_type(ctx.peek_exact(head.header_len, "ext header"), 0, head)
        ctx.skip(head.header_len)
        node._value["ext_type"] = ext_type
        parser = ctx.parser()
        node._value["data"] = parser.new_node(
            node,
            state=MsgpackParsingPayload,
            length=head.body_len,
            queue=head.body_len <= parser.defer_bytes,
            kind="bin",
            size=head.body_len,
        )
        node.set_length(head.header_len + head.body_len)
        ctx._next_state(MsgpackParsingComplete)
        return pparse.ASCEND


class MsgpackParsingPayload(MsgpackParsingState):
    """Leaf over exactly a payload: its value is the bytes, decoded for a str that is valid UTF-8."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = ctx.read_exact(ctx.size, "MessagePack payload") if ctx.size else b""
        node.set_length(ctx.size)
        node._value = data
        if ctx.kind == "str":
            try:
                node._value = data.decode("utf-8")
            except UnicodeDecodeError:
                pass
        ctx._next_state(MsgpackParsingComplete)
        return pparse.ASCEND


class MsgpackParsingComplete(MsgpackParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""
