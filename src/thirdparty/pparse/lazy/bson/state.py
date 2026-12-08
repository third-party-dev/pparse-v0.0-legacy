"""BSON parser states.

A step handles one element and checks all of it is there before changing
anything, so it can run again after ``EndOfDataException``. Nothing is
allocated from a declared size, and nesting is handled by queueing child nodes,
never by recursion.
"""

from __future__ import annotations

import struct
from typing import Any, Callable, TypeVar, Union

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bson import meta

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
        raise ctx.not_enough(e.needed, max(0, e.needed - 1), "BSON element") from None
    except ValueError as e:
        raise pparse.UnsupportedFormatException(str(e), offset=ctx.tell()) from None


def _text(data: bytes) -> Union[str, bytes]:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data


def _container(node: pparse.Node, offset: int, kind: str, size: int) -> pparse.Node:
    """A node for the document or array ``offset`` bytes ahead; it moves ``node`` past itself when done."""
    reader = node.ctx().reader()
    reader.skip(offset)
    child = node.ctx().parser().new_node(
        node,
        value=[] if kind == "array" else {},
        reader=reader,
        state=BsonParsingElements,
        queue=True,
        required=True,
        kind=kind,
        size=size,
    )
    child.ctx().skip(4)
    return child


def _leaf(node: pparse.Node, offset: int, length: int, kind: str, queue: bool, **kwargs: Any) -> pparse.Node:
    """A node over exactly ``length`` bytes, ``offset`` bytes ahead."""
    reader = node.ctx().reader()
    reader.skip(offset)
    kwargs.setdefault("state", BsonParsingPayload)
    return node.ctx().parser().new_node(node, reader=reader, length=length, queue=queue, kind=kind, size=length, **kwargs)


def _value(node: pparse.Node, element: meta.Element) -> Any:
    """The tree value of ``element``, which starts at ``node``'s position."""
    ctx = node.ctx()
    defer = ctx.parser().defer_bytes
    kind, offset, length = element.kind, element.offset, element.length

    if kind in ("document", "array"):
        return _container(node, offset, kind, length)
    if kind == "null":
        return None
    if kind in ("bool", "int32", "int64", "double"):
        data = ctx.peek_exact(offset + length, "BSON element")[offset:]
        if kind == "bool":
            return data == b"\x01"
        if kind == "double":
            return struct.unpack("<d", data)[0]
        return int.from_bytes(data, "little", signed=True)

    if kind == "string":
        offset, length = offset + 4, length - 5
        if length > defer:
            return _leaf(node, offset, length, "str", queue=False)
        value = _text(ctx.peek_exact(offset + length, "BSON string")[offset:])
        # Not text after all: a node over the payload, with a bytes value.
        return value if isinstance(value, str) else _leaf(node, offset, length, "str", queue=True)

    if kind == "binary":
        subtype = ctx.peek_exact(offset + 5, "BSON binary")[offset + 4]
        if subtype:
            return _leaf(node, offset, length, "binary", queue=True, value={}, state=BsonParsingBinary)
        offset, length = offset + 5, length - 5
        if length > defer:
            return _leaf(node, offset, length, "bytes", queue=False)
        return ctx.peek_exact(offset + length, "BSON binary")[offset:]

    # Tagged types are nodes, so they cannot be mistaken for plain values.
    if kind == "code_w_s":
        return _leaf(node, offset, length, kind, queue=True, value={}, state=BsonParsingCodeScope)
    return _leaf(node, offset, length, kind, queue=length <= defer, state=BsonParsingTagged)


def _add(node: pparse.Node, key: Any, value: Any) -> None:
    """Add an element to a document or array.

    A repeated key, or an array key that is not the next index, turns the value
    into a list of ``[key, value]`` lists so nothing is lost or renamed.
    """
    ctx = node.ctx()
    if not ctx.pairs:
        if ctx.kind == "array":
            if key == str(len(node._value)):
                node._value.append(value)
                return
            node._value = [[str(i), v] for i, v in enumerate(node._value)]
        else:
            if key not in node._value:
                node._value[key] = value
                return
            node._value = [[k, v] for k, v in node._value.items()]
        ctx.pairs = True
    node._value.append([key, value])


class BsonParsingState(pparse.State):
    """Base class of BSON parser states."""


class BsonParsingStream(BsonParsingState):
    """Root: one top-level document per step, until the data ends between two documents."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        # An empty file is not a complete stream: it may still be growing.
        if node._value and not ctx.peek(1):
            ctx._next_state(BsonParsingComplete)
            return pparse.ASCEND
        size = _checked(ctx, lambda: meta.document_size(_getter(ctx), 0))
        node._value.append(_container(node, 0, "document", size))
        return pparse.AGAIN


class BsonParsingElements(BsonParsingState):
    """Document or array: one element per step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        left = ctx.size - (ctx.tell() - node.tell())
        first = ctx.peek_exact(1, "BSON element")
        if first == b"\x00" or left <= 1:
            if first != b"\x00" or left != 1:
                raise pparse.UnsupportedFormatException(
                    "BSON document does not end at its declared size", offset=ctx.tell()
                )
            ctx.skip(1)
            ctx.finish(node)
            ctx._next_state(BsonParsingComplete)
            return pparse.ASCEND

        element = _checked(ctx, lambda: meta.element(_getter(ctx), left - 1))
        value = _value(node, element)
        # A child document moves this node past itself when it is done.
        if element.kind not in ("document", "array"):
            ctx.skip(element.offset + element.length)
        _add(node, _text(element.key), value)
        return pparse.AGAIN


class BsonParsingBinary(BsonParsingState):
    """Binary with a non-zero subtype: the subtype, and a child node over the data."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        subtype = ctx.peek_exact(5, "BSON binary")[4]
        length = ctx.size - 5
        node._value["subtype"] = subtype
        node._value["data"] = _leaf(node, 5, length, "bytes", queue=length <= ctx.parser().defer_bytes)
        node.set_length(ctx.size)
        ctx._next_state(BsonParsingComplete)
        return pparse.ASCEND


class BsonParsingCodeScope(BsonParsingState):
    """code_w_s: the code, and a child document holding its scope."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        get = _getter(ctx)
        end = _checked(ctx, lambda: meta.string_end(get, 4, ctx.size))
        size = _checked(ctx, lambda: meta.document_size(get, end, ctx.size))
        if end + size != ctx.size:
            raise pparse.UnsupportedFormatException("BSON code_w_s sizes disagree", offset=ctx.tell())
        node._value["code"] = _text(ctx.peek_exact(end - 1, "BSON code")[8:])
        node._value["scope"] = _container(node, end, "document", size)
        node.set_length(ctx.size)
        ctx._next_state(BsonParsingComplete)
        return pparse.ASCEND


class BsonParsingPayload(BsonParsingState):
    """Leaf over exactly a payload: its value is the bytes, decoded for a str that is valid UTF-8."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        data = ctx.read_exact(ctx.size, "BSON payload") if ctx.size else b""
        node.set_length(ctx.size)
        node._value = _text(data) if ctx.kind == "str" else data
        ctx._next_state(BsonParsingComplete)
        return pparse.ASCEND


class BsonParsingTagged(BsonParsingState):
    """Leaf of a tagged type (``ctx().kind``)."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        kind = ctx.kind
        data = ctx.read_exact(ctx.size, "BSON value") if ctx.size else b""
        value: Any = None  # undefined, minkey, maxkey
        if kind in ("objectid", "decimal128"):
            value = data
        elif kind in ("datetime", "timestamp"):
            value = int.from_bytes(data, "little", signed=kind == "datetime")
        elif kind == "regex":
            value = [_text(part) for part in data.split(b"\x00")[:2]]
        elif kind in ("javascript", "symbol"):
            value = _text(data[4:-1])
        elif kind == "dbpointer":
            value = [_text(data[4:-13]), data[-12:]]
        node.set_length(ctx.size)
        node._value = value
        ctx._next_state(BsonParsingComplete)
        return pparse.ASCEND


class BsonParsingComplete(BsonParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""
