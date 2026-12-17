"""NNEF flat graph, quantization and tensor file states."""

import re
from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow, source_window

from .text import TRIVIA, Tokens, statement

MAGIC = b"\x4e\xef"
HEADER = "<4s12I76s"
HEADER_SIZE = 128


def tensor_header(raw):
    prefix, length, rank, *other = raw
    if not prefix.startswith(MAGIC) or rank > 8:
        raise pparse.UnsupportedFormatException("invalid NNEF tensor header")
    *dims, bits, code, params = other
    shape = dims[:rank]
    count = prod(shape)
    if not 0 < bits <= 64 or any(dims[rank:]) or (count * bits + 7) // 8 != length:
        raise pparse.UnsupportedFormatException("invalid NNEF tensor extents or packed data length")
    return prefix, length, shape, count, bits, code, params


class NnefState(pparse.State):
    """Base class of NNEF parser states."""


class Complete(NnefState, pparse.CompleteState):
    """Terminal state."""


class TensorData(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "NNEF tensor values")
        ctx._next_state(Complete)
        return pparse.ASCEND


class TensorHeader(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        source = ctx.parser().source()
        data, base, size = source_window(source)
        prefix = bytes(ctx.peek_exact(4, "NNEF tensor signature"))
        if not prefix.startswith(MAGIC):
            raise pparse.UnsupportedFormatException("invalid NNEF tensor signature")
        if prefix[2:] != b"\x01\x00":
            node._value["version"] = f"{prefix[2]}.{prefix[3]}"
            return opaque(node, "Unknown NNEF tensor version", offset=4)

        _, length, shape, count, bits, code, params = tensor_header(ctx.peek_unpack(HEADER, "NNEF tensor header"))
        offset = HEADER_SIZE
        regions = []
        if size == offset + length + 4:
            offset += 4
            regions.append(
                dict(
                    kind="padding",
                    name="legacy header extension",
                    offset=128,
                    length=4,
                    evidence="NNEF-Tools legacy 132-byte header",
                )
            )
        if SourceWindow(source).bound(base, offset + length) != offset + length:
            raise pparse.UnsupportedFormatException("NNEF tensor exceeds its enclosing range")
        if size is not None and size > offset + length:
            raise pparse.UnsupportedFormatException("unexpected bytes after NNEF tensor")
        if offset > HEADER_SIZE:
            extra = ctx.peek_exact(offset, "legacy NNEF tensor header")[HEADER_SIZE:]
            if any(extra):
                raise pparse.UnsupportedFormatException("unexpected nonzero bytes in the legacy NNEF header extension")
        vendor, item = divmod(code, 1 << 16)
        if not vendor and item == 1 and int.from_bytes(params[:4], "little"):
            item = 4
        dtype = None
        if not vendor:
            if item == 0 and bits in (16, 32, 64):
                dtype = f"F{bits}"
            elif item in (1, 2, 3, 4) and bits in (8, 16, 32, 64):
                dtype = f"{'U' if item in (1, 2) else 'I'}{bits}"
            elif item == 5 and bits in (1, 8):
                dtype = "BOOL"
        node._value.update(
            version="1.0",
            shape=shape,
            elem_count=count,
            bits=bits,
            vendor=vendor,
            item_type=code & 0xFFFF,
            type=dtype,
            nbytes=length,
            offset=offset,
            quantized=not vendor and item in (2, 3),
            item_params=params[:32],
            reserved=params[32:],
            regions=regions,
            data=ctx.parser().new_node(node, reader=data.open(base + offset), length=length, state=TensorData),
        )
        ctx.skip(offset)
        ctx._next_state(TensorEnd)
        return pparse.AGAIN


class TensorEnd(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        length = node._value["nbytes"]
        if length:
            window = SourceWindow(ctx.parser().source())
            if not window.read(ctx.tell() + length - 1, 1):
                raise ctx.not_enough(length, window.remaining(ctx.tell()) or 0, "NNEF tensor data")
        ctx._next_state(Complete)
        return pparse.ASCEND


def opaque(node, reason, offset=None):
    ctx = node.ctx()
    window = SourceWindow(ctx.parser().source())
    start = ctx.tell() - window.start if offset is None else offset
    length = window.remaining(window.start + start)
    if length is None:
        raise ctx.not_enough(1, 0, "NNEF document length")
    node._value["regions"].append(
        dict(kind="opaque", name="unsupported NNEF structure", offset=start, length=length, evidence=reason)
    )
    ctx._next_state(Complete)
    return pparse.ASCEND


class Version(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        tokens, _, width = statement(ctx, (b";",))
        if len(tokens) != 2 or tokens[0] != b"version" or re.fullmatch(rb"[0-9]+\.[0-9]+", tokens[1]) is None:
            raise pparse.UnsupportedFormatException("missing NNEF version declaration")
        version = tokens[1].decode("ascii", "replace")
        if version != "1.0":
            result = opaque(
                node,
                "Unsupported NNEF graph version",
                offset=ctx.tell() - source_window(ctx.parser().source())[1] + width,
            )
            node._value["version"] = version
            return result
        ctx.skip(width)
        node._value["version"] = version
        ctx._next_state(GraphHeader)
        return pparse.AGAIN


class GraphHeader(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        raw, delim, width = statement(ctx, (b";", b"{"))
        tokens = Tokens(raw)
        kind = tokens.identifier()
        if kind == "extension" and delim == b";":
            extensions = []
            while tokens.peek() is not None:
                extensions.append(tokens.identifier())
            node._value.setdefault("extensions", []).extend(extensions)
        elif kind == "fragment":
            return opaque(node, "NNEF compound fragment definitions")
        elif kind == "graph" and delim == b"{":
            name = tokens.identifier()
            tokens.take(b"(")
            inputs = tokens.sequence(b")", tokens.identifier)
            tokens.take(b"->")
            tokens.take(b"(")
            outputs = tokens.sequence(b")", tokens.identifier)
            tokens.finish()
            node._value.update(name=name, inputs=inputs, outputs=outputs, nodes=[])
            ctx._next_state(Assignment)
        else:
            raise pparse.UnsupportedFormatException("invalid NNEF graph declaration")
        ctx.skip(width)
        return pparse.AGAIN


def references(value):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(reversed(item))
        elif isinstance(item, dict) and "ref" in item:
            yield item["ref"]


class Assignment(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        start = ctx.tell()
        raw, delim, width = statement(ctx, (b";", b"}"))
        if delim == b"}":
            if raw:
                raise pparse.UnsupportedFormatException("unterminated NNEF assignment")
            ctx.skip(width)
            ctx._next_state(GraphEnd)
            return pparse.AGAIN

        tokens = Tokens(raw)
        try:
            outputs = [tokens.value()]
            while tokens.peek() == b",":
                tokens.take(b",")
                outputs.append(tokens.value())
            tokens.take(b"=")
            call = tokens.call()
        except pparse.UnsupportedFormatException:
            if node._value.get("extensions"):
                return opaque(node, "Unsupported NNEF extension expression")
            raise
        base = source_window(ctx.parser().source())[1]
        call.update(
            index=len(node._value["nodes"]),
            outputs=list(references(outputs)),
            output_pattern=outputs,
            offset=start - base,
            length=width,
        )
        node._value["nodes"].append(call)
        ctx.skip(width)
        return pparse.AGAIN


class GraphEnd(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        remaining = window.remaining(ctx.tell())
        if remaining is None:
            raise ctx.not_enough(1, 0, "NNEF document end")
        if remaining:
            if remaining > 4096 or re.fullmatch(TRIVIA, ctx.peek(remaining)) is None:
                return opaque(node, "Bytes after the NNEF graph")
            ctx.skip(remaining)
        ctx._next_state(Complete)
        return pparse.ASCEND


class Quantization(NnefState):
    def parse_data(self, node):
        ctx = node.ctx()
        raw, delim, width = statement(ctx, (b";",), allow_eof=True)
        if delim is None:
            ctx.skip(width)
            ctx._next_state(Complete)
            return pparse.ASCEND
        tokens = Tokens(raw)
        name = tokens.string()
        tokens.take(b":")
        node._value.setdefault("entries", {})[name] = tokens.call()
        ctx.skip(width)
        return pparse.AGAIN
