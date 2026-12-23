"""Picks the kind of MediaPipe file, walks the records of a bundle and queues the protobuf parsers."""

from __future__ import annotations

import re
import struct
from typing import Any, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf.wire import fields, varint
from thirdparty.pparse.lib.derive import SourceWindow

LOCAL, CENTRAL, END, END64, LOCATOR64 = b"PK\x03\x04", b"PK\x01\x02", b"PK\x05\x06", b"PK\x06\x06", b"PK\x06\x07"
MAX_PADDING = 64  # the bundler aligns member data to 4; larger alignments are read too
MESSAGES = {
    "graph": ".mediapipe.CalculatorGraphConfig",
    "geometry": ".mediapipe.tasks.vision.face_geometry.proto.GeometryPipelineMetadata",
    "manifest": ".mediapipe.tasks.BundleManifest",
}
# CalculatorGraphConfig: field number -> wire type.
GRAPH_FIELDS = {
    1: 2, 6: 2, 7: 2, 8: 0, 9: 2, 10: 2, 11: 0, 12: 2, 13: 2, 14: 2, 15: 2, 16: 2, 17: 2, 18: 0, 19: 2, 20: 2, 21: 0, 22: 2,
    1001: 2, 1002: 2,
}  # fmt: skip
_NAME = re.compile(rb"[A-Za-z_][\w.:]*\Z")
_STREAM_NAME = re.compile(rb"[\w.:/-]+\Z")
_COMMENT = re.compile(rb"#[^\n]*")
_NODE = re.compile(rb"(?:\A|[\s}])node\s*:?\s*\{\s*(?:name\s*:\s*[\"'][^\"'\n]*[\"']\s*[,;]?\s*)?calculator\s*:\s*[\"']")
_STREAM = re.compile(rb"(?:\A|\s)(?:in|out)put_(?:stream|side_packet)\s*:")


def padding_before_header(head: bytes) -> Optional[int]:
    """Zero bytes before a zip local header at the start of ``head``; ``None`` when there is no header."""
    at = head[: MAX_PADDING + 4].find(LOCAL)
    return at if at >= 0 and not any(head[:at]) else None


def text_is_graph(head: bytes) -> bool:
    text = _COMMENT.sub(b"", head)
    return b"\0" not in head and _NODE.search(text) is not None and _STREAM.search(text) is not None


def message_kind(head: bytes, size: Optional[int], name: str) -> Optional[str]:
    """Which shipped message ``head`` starts, judged by its fields (protobuf has no signature)."""
    if name.rsplit("/", 1)[-1] == "manifest.pb":
        found = list(fields(head, size))
        return "manifest" if found and all(0 < n <= 3 and wire == 2 for n, wire, _body in found) else None
    # Mesh3d.vertex_type and primitive_type (both 0), then a packed or unpacked float: written first by the producer.
    if head[:1] == b"\x0a":
        length = varint(head, 1)
        if length and head[length[1] : length[1] + 4] == b"\x08\x00\x10\x00" and head[length[1] + 4 : length[1] + 5] in (b"\x1d", b"\x1a"):
            return "geometry" if size is None or length[0] + length[1] <= size else None
    calculators = streams = 0
    for number, wire, body in fields(head, size):
        if GRAPH_FIELDS.get(number) != wire:
            return None
        if number != 1 or body is None:
            continue
        calculator = None
        for inner, inner_wire, text in fields(body, len(body)):
            if inner_wire not in (0, 2) or not 0 < inner <= 1100:
                return None
            if inner == 2:
                calculator = text
            if inner in (3, 4, 5, 6):  # tag, index and name; a TensorFlow NodeDef has a message in field 5
                if text and not _STREAM_NAME.match(text):
                    return None
                streams += 1
        if not calculator or not _NAME.match(calculator):
            return None
        calculators += 1
    return "graph" if calculators and streams else None


class MediapipeState(pparse.State):
    """Base class of MediaPipe parser states."""


class Complete(MediapipeState, pparse.CompleteState):
    """Terminal state."""


class Start(MediapipeState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        source = ctx.parser().source()
        window = SourceWindow(source)
        head = window.read(window.start, 1 << 16)
        size = window.remaining(window.start)
        if len(head) < 4:
            raise ctx.not_enough(4, len(head), "MediaPipe file")
        if padding_before_header(head) is not None:
            node._value.update(kind="bundle", encoding="zip", members=[], regions=[])
            ctx._next_state(Record)
            return pparse.AGAIN
        if not any(head):
            if len(head) < MAX_PADDING:
                raise ctx.not_enough(MAX_PADDING + 4, len(head), "MediaPipe bundle")
            raise pparse.UnsupportedFormatException("not a MediaPipe file: starts with zeros")
        kind = message_kind(head, size, source.name())
        if kind is not None:
            from thirdparty.pparse.lazy.protobuf import configure_pparser

            parser = configure_pparser(
                pkg_namespace="thirdparty.pparse.data", relative_path="proto/mediapipe/mediapipe.pb",
                init_msgtype=MESSAGES[kind],
            )  # fmt: skip
            node._value.update(kind=kind, encoding="binary")
        elif text_is_graph(head):
            from thirdparty.pparse.lazy.protobuf_text import configure_pparser

            parser = configure_pparser()
            node._value.update(kind="graph", encoding="text")
        elif size is None or size < len(head) or len(head) < 1 << 16:
            raise ctx.not_enough(len(head) + 1, len(head), "MediaPipe message that can be told apart")
        else:
            raise pparse.UnsupportedFormatException("neither a MediaPipe bundle nor a calculator graph")
        node._value["message"] = parser(source).new_result_root(parent=node)
        ctx.queue(node._value["message"], required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


def _region(node: pparse.Node, kind: str, name: str, offset: int, length: int, **more: Any) -> None:
    node._value["regions"].append(dict(kind=kind, name=name, offset=offset, length=length, evidence="E5", **more))


class Record(MediapipeState):
    """One zip record per step, with the alignment fill in front of it."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        offset = ctx.tell() - window.start
        if window.ends_at(ctx.tell()):
            raise pparse.UnsupportedFormatException("MediaPipe bundle has no end of central directory")
        head = window.read(ctx.tell(), MAX_PADDING + 4)
        fill = len(head) - len(head.lstrip(b"\0"))
        if fill >= MAX_PADDING:
            raise pparse.UnsupportedFormatException(f"no zip record after the padding at {offset}")
        if fill == len(head) or len(head) < fill + 4:
            raise ctx.not_enough(fill + 4, len(head), "zip record signature")
        signature = head[fill : fill + 4]
        step = {LOCAL: self._member, CENTRAL: self._central, END: self._end, END64: self._end64, LOCATOR64: self._locator}.get(signature)
        if step is None:
            raise pparse.UnsupportedFormatException(f"no zip record at {offset + fill}: {signature!r}")
        length = step(node, window, ctx.tell() + fill)
        if fill:
            _region(node, "padding", "alignment", offset, fill, fill=0)
        node._value["regions"].sort(key=lambda region: region["offset"])
        ctx.skip(fill + length)
        if signature == END:
            ctx._next_state(Complete)
            return pparse.ASCEND
        return pparse.AGAIN

    @staticmethod
    def _need(node: pparse.Node, window: SourceWindow, at: int, length: int, what: str) -> bytes:
        data = window.read(at, length)
        if len(data) < length:
            raise node.ctx().not_enough(length, len(data), what)
        return data

    def _member(self, node: pparse.Node, window: SourceWindow, at: int) -> int:
        ctx = node.ctx()
        flags, method, crc, packed, size, name_len, extra_len = struct.unpack_from(
            "<6xHH4xIIIHH", self._need(node, window, at, 30, "zip local header")
        )
        head = 30 + name_len + extra_len
        text = self._need(node, window, at, head, "zip local header")
        if packed == size == 0xFFFFFFFF:
            size, packed = self._zip64(text[30 + name_len :])
        if method != 0 or flags & 0x0009 or packed != size:
            raise pparse.UnsupportedFormatException("MediaPipe bundle members are stored, unencrypted and of known size")
        name = text[30 : 30 + name_len].decode("utf-8" if flags & 0x800 else "cp437", "replace")
        if size:
            self._need(node, window, at + head + size - 1, 1, "bundle member data")
        source = ctx.parser().source()
        start = at - window.start
        child = pparse.BytesExtraction.child_of(source, f"{source.name()}/{name}", pparse.Range(window.data.open(at + head), size))
        node._value["members"].append(
            dict(name=name, offset=start + head, length=size, crc32=crc, child=source.children().index(child))
        )
        _region(node, "structure", f"local header {name}", start, head)
        _region(node, "embedded", name, start + head, size)
        return head + size

    @staticmethod
    def _zip64(extra: bytes) -> Tuple[int, int]:
        from thirdparty.pparse.lazy.zip.meta import zip64_extra_values

        values = zip64_extra_values(extra)
        if values is None or len(values) < 2:
            raise pparse.UnsupportedFormatException("zip64 member without its sizes")
        return values[0], values[1]

    def _central(self, node: pparse.Node, window: SourceWindow, at: int) -> int:
        name, extra, comment = struct.unpack_from("<HHH", self._need(node, window, at, 46, "zip central record"), 28)
        length = 46 + name + extra + comment
        self._need(node, window, at, length, "zip central record")
        _region(node, "structure", "central directory record", at - window.start, length)
        return length

    def _end(self, node: pparse.Node, window: SourceWindow, at: int) -> int:
        length = 22 + struct.unpack_from("<H", self._need(node, window, at, 22, "zip end record"), 20)[0]
        self._need(node, window, at, length, "zip end record")
        _region(node, "structure", "end of central directory", at - window.start, length)
        return length

    def _end64(self, node: pparse.Node, window: SourceWindow, at: int) -> int:
        length = 12 + struct.unpack_from("<Q", self._need(node, window, at, 12, "zip64 end record"), 4)[0]
        self._need(node, window, at + length - 1, 1, "zip64 end record")
        _region(node, "structure", "zip64 end of central directory", at - window.start, length)
        return length

    def _locator(self, node: pparse.Node, window: SourceWindow, at: int) -> int:
        self._need(node, window, at, 20, "zip64 locator")
        _region(node, "structure", "zip64 locator", at - window.start, 20)
        return 20
