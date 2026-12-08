"""UBJSON parser states.

A step handles one element and reads everything it needs before changing
anything, so it can run again after ``EndOfDataException``. Nothing is
allocated from a count or a length, and nesting is handled by queueing child
nodes, never by recursion.
"""

from __future__ import annotations

import struct
from typing import Any, Callable, TypeVar, Union

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ubjson import meta

T = TypeVar("T")


def _getter(ctx: pparse.NodeContext) -> meta.Get:
    def get(offset: int, n: int) -> bytes:
        reader = ctx.reader()
        reader.skip(offset)
        if reader.tell() != ctx.tell() + offset:
            return b""
        return reader.peek(n)

    return get


def _checked(ctx: pparse.NodeContext, decode: Callable[[], T]) -> T:
    """Run a ``meta`` decoder, turning its errors into parser exceptions."""
    try:
        return decode()
    except meta.Short as e:
        raise ctx.not_enough(e.needed, max(0, e.needed - 1), "UBJSON value") from None
    except ValueError as e:
        raise pparse.UnsupportedFormatException(str(e), offset=ctx.tell()) from None


def _text(data: bytes) -> Union[str, bytes]:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data


def _scalar(kind: str, data: bytes) -> Any:
    if kind in ("Z", "N"):
        return None
    if kind in ("T", "F"):
        return kind == "T"
    if kind == "C":
        return data.decode("ascii")
    if kind in ("d", "D"):
        return struct.unpack(">f" if kind == "d" else ">d", data)[0]
    return int.from_bytes(data, "big", signed=kind != "U")


def _leaf(node: pparse.Node, item: meta.Item, kind: str, queue: bool) -> pparse.Node:
    """A node over exactly the payload of ``item``."""
    reader = node.ctx().reader()
    reader.skip(item.offset)
    return node.ctx().parser().new_node(
        node,
        reader=reader,
        length=item.length,
        state=UbjsonParsingPayload,
        queue=queue,
        kind=kind,
        dtype=item.dtype,
        count=item.count,
        size=item.length,
    )


def _value(node: pparse.Node, kind: str, start: int, item: meta.Item) -> Any:
    """The tree value of ``item``, whose element (marker, if any) begins ``start`` bytes ahead."""
    ctx = node.ctx()
    defer = ctx.parser().defer_bytes

    if item.kind in ("array", "object"):
        # The child starts at its element, and moves this node past its end when done.
        reader = ctx.reader()
        reader.skip(start)
        child = ctx.parser().new_node(
            node,
            value=[] if item.kind == "array" else {},
            reader=reader,
            state=UbjsonParsingItems,
            queue=True,
            required=True,
            kind=item.kind,
            dtype=item.dtype,
            count=item.count,
        )
        child.ctx().skip(item.offset - start)
        return child
    if item.kind in ("typed", "repeat"):
        return _leaf(node, item, item.kind, queue=item.length <= defer)
    if item.kind == "high":
        return _leaf(node, item, "H", queue=item.length <= defer)
    if item.kind == "string":
        if item.length > defer:
            return _leaf(node, item, "str", queue=False)
        value = _text(ctx.peek_exact(item.offset + item.length, "UBJSON string")[item.offset :])
        # Not text after all: a node over the payload, with a bytes value.
        return value if isinstance(value, str) else _leaf(node, item, "str", queue=True)
    return _scalar(kind, ctx.peek_exact(item.offset + item.length, "UBJSON value")[item.offset :])


def _add(node: pparse.Node, key: Any, value: Any) -> None:
    """Add an element. A repeated key turns an object into a list of ``[key, value]`` lists."""
    ctx = node.ctx()
    if ctx.kind != "object":
        node._value.append(value)
        return
    if not ctx.pairs:
        if key not in node._value:
            node._value[key] = value
            return
        node._value = [[k, v] for k, v in node._value.items()]
        ctx.pairs = True
    node._value.append([key, value])


def _decode_element(node: pparse.Node) -> None:
    """Decode the next element (in an object: key and value) of ``node`` and add it."""
    ctx = node.ctx()
    get = _getter(ctx)
    pos, key = 0, None

    if ctx.kind == "object":
        length, begin = _checked(ctx, lambda: meta.integer(get, 0))
        _checked(ctx, lambda: meta.present(get, begin, length))
        pos = begin + length
        key = _text(ctx.peek_exact(pos, "UBJSON key")[begin:])

    kind = ctx.dtype
    start = pos
    if not kind:
        kind = _checked(ctx, lambda: meta.marker(get, pos))
        while kind == "N":  # a no-op between a key and its value
            pos += 1
            kind = _checked(ctx, lambda: meta.marker(get, pos))
        start = pos
        pos += 1
    item = _checked(ctx, lambda: meta.item(get, kind, pos))
    value = _value(node, kind, start, item)
    # A child container moves this node past itself when it is done.
    if item.kind not in ("array", "object"):
        ctx.skip(item.offset + item.length)
    _add(node, key, value)


class UbjsonParsingState(pparse.State):
    """Base class of UBJSON parser states."""


class UbjsonParsingStream(UbjsonParsingState):
    """Root: one top-level value per step, until the data ends between two values."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = ctx.peek(1)
        # An empty file is not a complete stream: it may still be growing.
        if node._value and not first:
            ctx._next_state(UbjsonParsingComplete)
            return pparse.ASCEND
        if first == b"N":
            ctx.skip(1)
        else:
            _decode_element(node)
        return pparse.AGAIN


class UbjsonParsingItems(UbjsonParsingState):
    """Array or object: one element per step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        done = ctx.count == 0
        if not done and not ctx.dtype:
            first = ctx.peek_exact(1, "UBJSON element")
            if first == b"N":
                ctx.skip(1)
                return pparse.AGAIN
            if ctx.count < 0 and first == (b"]" if ctx.kind == "array" else b"}"):
                ctx.skip(1)
                done = True
        if done:
            ctx.finish(node)
            ctx._next_state(UbjsonParsingComplete)
            return pparse.ASCEND
        _decode_element(node)
        if ctx.count > 0:
            ctx.count -= 1
        return pparse.AGAIN


class UbjsonParsingPayload(UbjsonParsingState):
    """Leaf over exactly a payload.

    Its value is the bytes (a packed array), text (str and H) or ``None``
    (``repeat``).
    """


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = ctx.read_exact(ctx.size, "UBJSON payload") if ctx.size else b""
        node.set_length(ctx.size)
        if ctx.kind in ("str", "H"):
            node._value = _text(data)
        else:
            node._value = None if ctx.kind == "repeat" else data
        ctx._next_state(UbjsonParsingComplete)
        return pparse.ASCEND


class UbjsonParsingComplete(UbjsonParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""
