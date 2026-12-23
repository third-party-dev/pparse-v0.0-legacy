"""Paddle Lite ``.nb`` states: header, FlatBuffers topology, parameters (meta_version 2 records or 1 combined).

See docs/formats/FORMAT-paddle.md, "File map" P5. Offsets in the value are relative to the start of the extraction.
"""

from __future__ import annotations

import json
import struct
from importlib import resources
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lazy.flatbuffers.meta import FlatbuffersSchema
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.fbs import extents  # structure-only walk; view/fbs depends on lib alone

HEADER_SIZE = 26  # u16 meta_version, char[16] opt_version, u64 topo_size (E4)
META_VERSIONS = (1, 2)
VPMN = b"VPMN"  # OpenVX NBG, also named .nb (FORMAT-rknn); never Paddle
RECORD_MIN = 8  # u32 total_size + u32 fb_offset
PARAMS_HEADER_MIN = 6  # u16 count + u32 max_tensor_size
FB_ALIGN = 4  # FlatBuffers minimum alignment: a finished buffer is a multiple of it (E3: tiny_v1.nb)
FB_MIN = 8  # smallest FlatBuffers buffer: root offset + a vtable/table pair would not fit below this
SCHEMAS = "fbs/paddle_lite"


class PaddleLiteState(pparse.State):
    """Base class of Paddle Lite parser states."""


class Complete(PaddleLiteState, pparse.CompleteState):
    """Terminal state."""


def read_header(head: bytes) -> Optional[Dict[str, Any]]:
    """``meta_version``, ``opt_version`` and ``topo_size`` from the first 26 bytes, ``None`` when they do not fit."""
    if len(head) < HEADER_SIZE or head[:4] == VPMN:
        return None
    meta_version, = struct.unpack_from("<H", head, 0)
    raw = head[2:18]
    text = raw.split(b"\0", 1)[0]
    if meta_version not in META_VERSIONS or not text.startswith(b"v") or raw[len(text):].strip(b"\0"):
        return None
    if not all(0x20 < byte < 0x7F for byte in text):
        return None
    topo_size, = struct.unpack_from("<Q", head, 18)
    return dict(meta_version=meta_version, opt_version=text.decode("ascii"), topo_size=topo_size)


def embed(node: pparse.Node, label: str, length: int, schema: str) -> pparse.Node:
    """Queue a FlatBuffers parse of the next ``length`` bytes (a child extraction) and step over them."""
    ctx = node.ctx()
    source = ctx.parser().source()
    window = SourceWindow(source)
    position = ctx.tell()
    if not window.read(position + length - 1, 1):
        raise ctx.not_enough(length, window.remaining(position) or 0, f"Paddle Lite {label}")
    child = pparse.BytesExtraction.child_of(source, f"{source.name()}/{label}", pparse.Range(window.data.open(position), length))
    parser = flatbuffers(pkg_namespace="thirdparty.pparse.data", relative_path=f"{SCHEMAS}/{schema}.json")(child, "flatbuffers")
    root = parser.new_result_root(parent=node)
    ctx.queue(root, required=False)
    ctx.skip(length)
    return root


def problem(node: pparse.Node, text: str) -> None:
    node._value["problems"].append(text)


class Header(PaddleLiteState):
    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        head = bytes(ctx.peek(HEADER_SIZE))
        if head[:4] == VPMN:
            raise pparse.UnsupportedFormatException("VPMN .nb is OpenVX NBG, not Paddle Lite")
        if len(head) < HEADER_SIZE:
            if window.remaining(ctx.tell()) is None or len(head) == window.remaining(ctx.tell()):
                if self._naive(node, head):
                    return pparse.ASCEND
            raise ctx.not_enough(HEADER_SIZE, len(head), "Paddle Lite header")
        found = read_header(head)
        if found is None:
            if self._naive(node, head):
                return pparse.ASCEND
            raise pparse.UnsupportedFormatException("not a Paddle Lite .nb (meta_version 1/2 header)")
        if found["topo_size"] < FB_MIN:
            raise pparse.UnsupportedFormatException(f"Paddle Lite topology of {found['topo_size']} bytes")
        ctx.peek_exact(HEADER_SIZE, "Paddle Lite header")
        start = ctx.tell()
        ctx.skip(HEADER_SIZE)
        try:
            program = embed(node, "topology", found["topo_size"], "framework")
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        node._value.update(found, form="flatbuffers", topology_offset=start + HEADER_SIZE - window.start, program=program)
        ctx._next_state(ParamsHeader if found["meta_version"] == 2 else Combined)
        return pparse.AGAIN

    @staticmethod
    def _naive(node: pparse.Node, head: bytes) -> bool:
        """The legacy naive buffer has no header (FORMAT-paddle.md P5): claimed only by a ``.nb`` name, kept opaque."""
        ctx = node.ctx()
        source = ctx.parser().source()
        if not str(source.name() or "").lower().endswith(".nb"):
            return False
        window = SourceWindow(source)
        length = window.remaining(ctx.tell())
        if length is None:
            return False
        node._value.update(form="naive")
        node._value["regions"].append(
            dict(kind="opaque", name="naive buffer", offset=ctx.tell() - window.start, length=length,
                 evidence="legacy Paddle Lite naive buffer (no header, not decoded)")
        )  # fmt: skip
        ctx.skip(length)
        ctx._next_state(Complete)
        return True


class ParamsHeader(PaddleLiteState):
    """meta_version 2: ``u16 version, u16 meta_size, meta, u16 header_size, header (u16 count, u32 max_tensor_size)``."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        start = ctx.tell()
        version, meta_size = struct.unpack("<HH", bytes(ctx.peek_exact(4, "Paddle Lite params header")))
        head = bytes(ctx.peek_exact(4 + meta_size + 2, "Paddle Lite params header"))
        header_size, = struct.unpack_from("<H", head, 4 + meta_size)
        whole = bytes(ctx.peek_exact(6 + meta_size + header_size, "Paddle Lite params header"))
        if version != 0:
            problem(node, f"params version {version} (the reader requires 0)")
        if header_size < PARAMS_HEADER_MIN:
            problem(node, f"params header_size {header_size} below 6")
            ctx._next_state(Rest)
            return pparse.AGAIN
        count, max_tensor_size = struct.unpack_from("<HI", whole, 6 + meta_size)
        ctx.skip(len(whole))
        left = window.remaining(ctx.tell())
        node._value.update(
            params_version=version, meta_size=meta_size, header_size=header_size, param_count=count,
            max_tensor_size=max_tensor_size, params_header_offset=start - window.start, params_header_size=len(whole),
            params=[],
        )  # fmt: skip
        if left is not None and count * RECORD_MIN > left:
            problem(node, f"{count} parameter records cannot fit in the {left} bytes left")
            ctx._next_state(Rest)
            return pparse.AGAIN
        ctx._next_state(ParamRecord)
        return pparse.AGAIN


class ParamRecord(PaddleLiteState):
    """One ``u32 total_size, u32 fb_offset, padding, ParamDesc`` record per run."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        params = node._value["params"]
        if len(params) == node._value["param_count"]:
            ctx._next_state(Rest)
            return pparse.AGAIN
        window = SourceWindow(ctx.parser().source())
        start = ctx.tell()
        total_size, fb_offset = struct.unpack("<II", bytes(ctx.peek_exact(RECORD_MIN, "Paddle Lite parameter record")))
        if fb_offset < 4 or fb_offset + FB_MIN > total_size:
            problem(node, f"parameter record {len(params)} at {start - window.start}: fb_offset {fb_offset}, total_size {total_size}")
            ctx._next_state(Rest)
            return pparse.AGAIN
        ctx.skip(4 + fb_offset)  # a record past the end makes embed raise not_enough; the state then resumes here
        try:
            desc = embed(node, f"param{len(params)}", total_size - fb_offset, "ParamDesc")
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        params.append(dict(offset=start - window.start, total_size=total_size, fb_offset=fb_offset, desc=desc))
        return pparse.AGAIN


_COMBINED_SCHEMA: Optional[FlatbuffersSchema] = None


def combined_schema() -> FlatbuffersSchema:
    global _COMBINED_SCHEMA
    if _COMBINED_SCHEMA is None:
        text = (resources.files("thirdparty.pparse.data") / SCHEMAS / "CombinedParamsDesc.json").read_text()
        _COMBINED_SCHEMA = FlatbuffersSchema(json.loads(text))
    return _COMBINED_SCHEMA


class Combined(PaddleLiteState):
    """meta_version 1: one ``CombinedParamsDesc`` after the topology (source only, no public sample).

    No field gives its length (the writer stops at the end of the buffer), so the extent is found by walking the
    buffer's objects: the end of the last one. A walk that runs past the available bytes is a cut file and waits
    for more; bytes after the buffer become an opaque region.
    """

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        position = ctx.tell()
        start = position - window.start
        node._value["combined_offset"] = start
        try:
            found, problems = extents(window, combined_schema(), start=start)
        except ValueError as error:  # the root offset itself is not there yet
            raise ctx.not_enough(FB_MIN, window.remaining(position) or 0, f"Paddle Lite combined params ({error})")
        cut = [p for p in problems if "outside the file" in p or "past the end" in p]
        if cut:
            raise ctx.not_enough(1, 0, f"Paddle Lite combined params ({cut[0]})")
        if problems or not found:
            problem(node, "combined params: " + "; ".join(problems or ["no objects"]))
            ctx._next_state(Rest)
            return pparse.AGAIN
        length = max(e.offset + e.length for e in found) - start
        pad = -length % FB_ALIGN  # the builder ends the buffer on its alignment (zero fill after the last string)
        if pad:
            tail = window.read(position + length, pad)
            if len(tail) < pad:
                raise ctx.not_enough(length + pad, window.remaining(position) or 0, "Paddle Lite combined params")
            if tail == bytes(pad):
                length += pad
        node._value["combined"] = embed(node, "params", length, "CombinedParamsDesc")
        ctx._next_state(Rest)
        return pparse.AGAIN


class Rest(PaddleLiteState):
    """Bytes after the last record (none in a well-formed file) stay opaque."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        position = ctx.tell()
        length = window.remaining(position)
        if length is None:
            raise ctx.not_enough(1, 0, "Paddle Lite length")
        if length:
            node._value["regions"].append(
                dict(kind="opaque", name="trailing bytes", offset=position - window.start, length=length,
                     evidence="after the last parameter record" if not node._value["problems"] else "; ".join(node._value["problems"]))
            )  # fmt: skip
            ctx.skip(length)
        ctx._next_state(Complete)
        return pparse.ASCEND
