"""Sequential protobuf text states. Required children return the cursor to the parent."""

from __future__ import annotations

from typing import Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf_text import lex
from thirdparty.pparse.lib.memory import admit


class TextContext(pparse.NodeContext):
    XML_FIELDS = ("closing", "field", "has_colon", "list_mode", "can_close", "parts")

    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.closing = b""
        self.field = ""
        self.has_colon = False
        self.list_mode = "either"
        self.can_close = True
        self.parts: list[bytes] = []


class TextParsingState(pparse.State):
    """Base class for protobuf text parser states."""


class TextParsingComplete(TextParsingState, pparse.CompleteState):
    """A message or list has reached its end."""


def _trivia(ctx: TextContext, *, eof: bool = False) -> bytes:
    reader = ctx.dup()
    first = lex.trivia(reader)
    if not first and (not eof or not lex.at_end(reader)):
        raise lex.short(reader, "field, value, or closing delimiter")
    ctx.seek(reader.tell())
    return first


def _finish(node: pparse.Node) -> int:
    ctx = node.ctx()
    if ctx.closing:
        ctx.finish(node)
    ctx._next_state(TextParsingComplete)
    return pparse.ASCEND


class TextParsingStart(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        prefix = bytes(ctx.peek(len(lex.BOM)))
        if prefix == lex.BOM:
            ctx.skip(len(lex.BOM))
        elif lex.BOM.startswith(prefix) and (prefix or not lex.at_end(ctx.dup())):
            raise ctx.not_enough(len(lex.BOM), len(prefix), "protobuf text UTF-8 signature")
        ctx._next_state(TextParsingMessage)
        return pparse.AGAIN


class TextParsingMessage(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = _trivia(ctx, eof=not ctx.closing)
        if first == ctx.closing:
            ctx.skip(len(first))
            return _finish(node)

        reader = ctx.dup()
        field = lex.name(reader)
        ctx.mark_field_start()
        ctx.seek(reader.tell())
        ctx.field = field
        ctx._next_state(TextParsingColon)
        return pparse.AGAIN


class TextParsingColon(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        ctx.has_colon = _trivia(ctx) == b":"
        if ctx.has_colon:
            ctx.skip(1)
        ctx._next_state(TextParsingValue)
        return pparse.AGAIN


def _store(node: pparse.Node, kind: str, value: object) -> None:
    ctx = node.ctx()
    record = {"kind": kind, "value": value, "offset": ctx.field_start()}
    if ctx.closing == b"]":
        ctx._next_state(TextParsingListSeparator)
    else:
        record["name"] = ctx.field
        ctx._next_state(TextParsingFieldSeparator)
    node._value.append(record)


class TextParsingValue(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = _trivia(ctx)
        in_list = ctx.closing == b"]"
        msg = first in (b"{", b"<")
        if in_list:
            if (ctx.list_mode == "messages" and not msg) or (ctx.list_mode == "scalars" and msg):
                raise lex.invalid(ctx.tell(), "cannot mix messages and scalars in a list")
            if first == b"[":
                raise lex.invalid(ctx.tell(), "nested lists are not allowed")
        elif "/" in ctx.field and not msg:
            raise lex.invalid(ctx.tell(), "an expanded Any field must contain a message")
        elif not ctx.has_colon and not msg and first != b"[":
            raise lex.invalid(ctx.tell(), "expected ':' before scalar value")

        if msg or first == b"[":
            kind = "message" if msg else "list"
            state = TextParsingMessage if msg else TextParsingList
            closing = {b"{": b"}", b"<": b">", b"[": b"]"}[first]
            mode = "either" if ctx.has_colon or msg else "messages"
            if in_list:
                ctx.list_mode = "messages"
            child = ctx.parser().new_node(node, value=[], state=state, closing=closing, list_mode=mode)
            child.ctx().skip(1)
            _store(node, kind, child)
            ctx.queue(child, required=True)
        elif first in (b"'", b'"'):
            ctx.parts = []
            ctx._next_state(TextParsingQuoted)
        else:
            reader = ctx.dup()
            kind, value = lex.scalar(reader, root=not ctx.closing)
            ctx.seek(reader.tell())
            if in_list:
                ctx.list_mode = "scalars"
            _store(node, kind, value)
        return pparse.AGAIN


class TextParsingQuoted(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = _trivia(ctx, eof=not ctx.closing and bool(ctx.parts))
        if first in (b"'", b'"'):
            reader = ctx.dup()
            part = lex.quoted(reader)
            ctx.seek(reader.tell())
            ctx.parts.append(part)
        else:
            admit(sum(map(len, ctx.parts)), "protobuf text concatenated string")
            if ctx.closing == b"]":
                ctx.list_mode = "scalars"
            _store(node, "string", b"".join(ctx.parts))
            ctx.parts = []
        return pparse.AGAIN


class TextParsingFieldSeparator(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if _trivia(ctx, eof=not ctx.closing) in (b";", b","):
            ctx.skip(1)
        ctx._next_state(TextParsingMessage)
        return pparse.AGAIN


class TextParsingList(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = _trivia(ctx)
        if first == b"]":
            if not ctx.can_close:
                raise lex.invalid(ctx.tell(), "expected an item after comma")
            ctx.skip(1)
            return _finish(node)
        ctx.mark_field_start()
        ctx._next_state(TextParsingValue)
        return pparse.AGAIN


class TextParsingListSeparator(TextParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        first = _trivia(ctx)
        if first == b"]":
            ctx.skip(1)
            return _finish(node)
        if first != b",":
            raise lex.invalid(ctx.tell(), "expected ',' or ']' after list item")
        ctx.skip(1)
        ctx.can_close = False
        ctx._next_state(TextParsingList)
        return pparse.AGAIN
