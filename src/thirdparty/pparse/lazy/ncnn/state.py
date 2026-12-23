"""ncnn graph states: one layer per step, each re-runnable on short data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import meta
from thirdparty.pparse.lib.derive import SourceWindow


class NcnnState(pparse.State):
    """Base class of ncnn parser states."""


class Complete(NcnnState, pparse.CompleteState):
    """Terminal state."""


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def relative(node: pparse.Node) -> int:
    ctx = node.ctx()
    return ctx.tell() - SourceWindow(ctx.parser().source()).start


def peek_line(ctx: Any) -> Tuple[bytes, int]:
    """The next line and the bytes it takes.

    Every known writer ends its last line, so a line without a newline is a cut file: accepting it would turn
    half a blob name into a layer.
    """
    window = 1024
    while True:
        data = bytes(ctx.peek(window))
        found = data.find(b"\n")
        if found >= 0:
            return data[:found], found + 1
        if len(data) > meta.MAX_LINE:
            raise _bad(f"ncnn layer line longer than {meta.MAX_LINE} bytes")
        if len(data) < window:
            raise ctx.not_enough(len(data) + 1, len(data), "ncnn line")
        window *= 4


def _start(node: pparse.Node, encoding: str, layers: int, blobs: int, legacy: bool = False) -> None:
    if not 0 < layers <= meta.MAX_COUNT or not 0 <= blobs <= meta.MAX_COUNT:
        raise _bad(f"implausible ncnn counts: {layers} layers, {blobs} blobs")
    node._value.update(
        encoding=encoding, dialect="ncnn", legacy=legacy, layer_count=layers, blob_count=blobs, layers=[], regions=[]
    )


class Start(NcnnState):
    """The first four bytes tell the binary form from the text form."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        magic = int.from_bytes(ctx.peek_exact(4, "ncnn magic"), "little")
        ctx._next_state(BinaryHeader if magic == meta.MAGIC else TextHeader)
        return pparse.AGAIN


class TextHeader(NcnnState):
    """``7767517`` then ``<layers> <blobs>``; the first releases wrote only the counts."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        line, used = peek_line(ctx)
        words = line.split()
        legacy = len(words) == 2
        if not legacy:
            if words != [str(meta.MAGIC).encode()]:
                raise _bad("not an ncnn graph: no 7767517 line")
            start = ctx.tell()
            ctx.skip(used)
            try:
                line, used = peek_line(ctx)
            except pparse.EndOfDataException:
                ctx.seek(start)
                raise
            words = line.split()
        if len(words) != 2 or not all(word.isdigit() and len(word) < 10 for word in words):
            raise _bad("ncnn graph without a '<layers> <blobs>' line")
        _start(node, "text", int(words[0]), int(words[1]), legacy)
        ctx.skip(used)
        ctx._next_state(TextLayer)
        return pparse.AGAIN


class TextLayer(NcnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        index = len(root["layers"])
        if index == root["layer_count"]:
            ctx._next_state(Tail)
            return pparse.AGAIN
        raw, used = peek_line(ctx)
        words = meta.split_line(raw.decode("utf-8", errors="replace"))
        if words:
            root["layers"].append(self._layer(root, index, words, relative(node), len(raw)))
        ctx.skip(used)
        return pparse.AGAIN

    @staticmethod
    def _layer(root: Dict[str, Any], index: int, words: List[str], offset: int, length: int) -> Dict[str, Any]:
        if len(words) < 4 or not (words[2].isdigit() and words[3].isdigit()):
            raise _bad(f"ncnn layer {index}: expected '<type> <name> <inputs> <outputs> ...'")
        inputs, outputs = (int(word) if len(word) < 10 else meta.MAX_COUNT + 1 for word in words[2:4])
        rest = words[4:]
        if inputs + outputs > len(rest):
            raise _bad(f"ncnn layer {index} ({words[1]}): {inputs} + {outputs} blobs do not fit its line")
        params: Dict[str, Any] = {}
        for position, token in enumerate(rest[inputs + outputs :]):
            if root["legacy"] and "=" not in token:
                params[str(position)] = meta.number(token)
                continue
            try:
                key, value = meta.text_param(token)
            except ValueError as error:
                raise _bad(f"ncnn layer {index} ({words[1]}): {error}") from None
            params[key] = value
        if meta.is_pnnx(words[0], list(params)):
            root["dialect"] = "pnnx"
        return dict(
            index=index, type=words[0], name=words[1], inputs=rest[:inputs], outputs=rest[inputs : inputs + outputs],
            params=params, offset=offset, length=length,
        )


class BinaryHeader(NcnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        magic, layers, blobs = ctx.peek_unpack("<iii", "ncnn binary header")
        if magic != meta.MAGIC:
            raise _bad(f"bad ncnn magic {magic:#x}")
        _start(node, "binary", layers, blobs)
        ctx.skip(12)
        ctx._next_state(BinaryLayer)
        return pparse.AGAIN


class BinaryLayer(NcnnState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        root = node._value
        index = len(root["layers"])
        if index == root["layer_count"]:
            ctx._next_state(Tail)
            return pparse.AGAIN
        start, offset = ctx.tell(), relative(node)
        try:
            layer = self._read(ctx, index, root["blob_count"])
        except pparse.EndOfDataException:
            ctx.seek(start)  # the whole record is read again when more data arrives
            raise
        layer.update(offset=offset, length=ctx.tell() - start)
        root["layers"].append(layer)
        return pparse.AGAIN

    @staticmethod
    def _read(ctx: Any, index: int, blob_count: int) -> Dict[str, Any]:
        kind, inputs, outputs = ctx.unpack("<iii", "ncnn layer")
        if kind < 0 or not 0 <= inputs <= meta.MAX_COUNT or not 0 <= outputs <= meta.MAX_COUNT:
            raise _bad(f"ncnn layer {index}: impossible type or blob counts")
        blobs = ctx.unpack(f"<{inputs + outputs}i", "ncnn layer blobs")
        if any(not 0 <= blob < blob_count for blob in blobs):
            raise _bad(f"ncnn layer {index}: blob index out of range")
        params: Dict[str, Any] = {}
        while True:
            key = ctx.read_i32()
            if key == meta.PARAM_END:
                break
            base = meta.STRING_BASE if key <= meta.STRING_BASE else meta.ARRAY_BASE if key <= meta.ARRAY_BASE else 0
            number = base - key if base else key
            if not 0 <= number < meta.MAX_PARAM_ID:
                raise _bad(f"ncnn layer {index}: parameter id {key}")
            if not base:
                value: Any = ctx.read_i32()
            else:
                count = ctx.read_i32()
                if count < 0 or (base == meta.STRING_BASE and count > meta.MAX_STRING):
                    raise _bad(f"ncnn layer {index}: parameter {number} has length {count}")
                if base == meta.STRING_BASE:
                    value = bytes(ctx.read_exact(meta.align4(count), "ncnn string"))[:count].decode("utf-8", "replace")
                else:
                    raw = ctx.peek_exact(4 * count, "ncnn array")  # checks the length before anything is built
                    value = [int.from_bytes(raw[i : i + 4], "little", signed=True) for i in range(0, len(raw), 4)]
                    ctx.skip(4 * count)
            params[str(number)] = value
        return dict(
            index=index, type=meta.type_name(kind), type_index=kind, name=str(index),
            inputs=[str(blob) for blob in blobs[:inputs]], outputs=[str(blob) for blob in blobs[inputs:]], params=params,
        )


class Tail(NcnnState):
    """ncnn stops after ``layer_count`` layers; whatever follows is kept as a region."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        length: Optional[int] = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(1, 0, "ncnn graph length")
        if length:
            blank = length <= 4096 and not window.read(ctx.tell(), length).strip()
            node._value["regions"].append(
                dict(
                    kind="padding" if blank else "opaque", name="after the last layer", offset=relative(node), length=length,
                    evidence="net.cpp reads layer_count layers",
                )
            )
        ctx._next_state(Complete)
        return pparse.ASCEND
