"""Imagination IMGDNN IR files: a 13-byte header in front of an NNVM IR blob (docs/formats/FORMAT-imgdnn.md).

The SDK's ``imgdnnCreateNetworkFromIR(arch, arch_size, params, params_size)`` takes two such files: the
architecture (NNVM graph JSON) and the parameters (TVM parameter list). Both start with::

    "IMGDNN" "00" <major digit> "00" <minor digit> "\\n"      (SDK 1.7 accepts only 1.7)

The header layout comes from the reader's own check in ``libimgdnn.so`` (E4, static disassembly). That the
bodies are NNVM JSON and TVM parameters is from the same library (JSON loader traced; parameter loader not
traced) and has not been confirmed on a vendor sample (yannt-1pb child task). Value of the root (key ``imgdnn``)::

    format: "imgdnn", header: "valid" | "invalid", data_offset,
    version: {major, minor}, body: "arch" | "params" | "unknown", child: <root of the nested parse>
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tvm.state import PARAMS
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.imgdnn"
MAGIC = b"IMGDNN"  # Netron imgdnn.js and libimgdnn.so strncmp(data, "IMGDNN", 6)
HEADER_LENGTH = 13  # libimgdnn.so imgdnnCreateNetworkFromIR, 0x3ba1a0-0x3ba298; E4
SDK_VERSION = (1, 7)  # the only IR version the Paddle-Lite demo SDK accepts ("Invalid IR version, expected")
LABEL = "IMGDNN IR"
WHITESPACE = b" \t\r\n\xef\xbb\xbf"
BODIES = {"arch": ("thirdparty.pparse.lazy.json", "json", "arch.json"), "params": ("thirdparty.pparse.lazy.tvm", "tvm", "params")}


def parse_header(head: bytes) -> Optional[Tuple[int, int]]:
    """``(major, minor)`` when ``head`` starts with a well-formed IMGDNN header, else ``None``.

    The library only checks ``<= '9'`` on the digits; a byte below ``'0'`` is refused here as well.
    """
    head = bytes(head[:HEADER_LENGTH])
    if len(head) < HEADER_LENGTH or head[:6] != MAGIC or head[6:8] != b"00" or head[9:11] != b"00" or head[12] != 0x0A:
        return None
    if not (0x30 <= head[8] <= 0x39 and 0x30 <= head[11] <= 0x39):
        return None
    return head[8] - 0x30, head[11] - 0x30


def header_prefix_ok(head: bytes) -> bool:
    """Whether ``head`` (possibly shorter than the header) can still become a valid header."""
    pattern = [MAGIC[i : i + 1] for i in range(6)] + [b"0", b"0", None, b"0", b"0", None, b"\n"]
    for byte, want in zip(bytes(head[:HEADER_LENGTH]), pattern):
        if (want is None and not 0x30 <= byte <= 0x39) or (want is not None and bytes([byte]) != want):
            return False
    return True


def body_kind(body: bytes) -> Optional[str]:
    """``arch``, ``params`` or ``unknown`` from the first bytes after the header; ``None`` if more are needed."""
    text = body.lstrip(WHITESPACE)
    if text[:1] == b"{":
        return "arch"
    if body[:8] == PARAMS:
        return "params"
    if not text or (len(body) < 8 and PARAMS.startswith(body)):
        return None
    return "unknown"


class ImgdnnState(pparse.State):
    """Base class of IMGDNN parser states."""


class Complete(ImgdnnState, pparse.CompleteState):
    """Terminal state."""


class Header(ImgdnnState):
    """The 13-byte header; a file with the magic but another header is kept whole as one opaque region."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if bytes(ctx.peek_exact(len(MAGIC), "IMGDNN magic")) != MAGIC:
            raise pparse.UnsupportedFormatException("no IMGDNN magic")
        window = SourceWindow(ctx.parser().source())
        head = bytes(ctx.peek(HEADER_LENGTH))
        if len(head) < HEADER_LENGTH and header_prefix_ok(head):
            # a cut file may grow: only a byte that breaks the pattern makes the header invalid
            raise ctx.not_enough(HEADER_LENGTH, len(head), "IMGDNN header")
        version = parse_header(head)
        if version is None:
            node._value.update(header="invalid", data_offset=ctx.tell() - window.start)
            ctx._next_state(Complete)
            return pparse.ASCEND
        node._value.update(header="valid", version={"major": version[0], "minor": version[1]})
        ctx.skip(HEADER_LENGTH)
        ctx._next_state(Body)
        return pparse.AGAIN


class Body(ImgdnnState):
    """Hand the bytes after the header to the JSON (arch) or TVM (params) parser as a child extraction."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        parser = ctx.parser()
        window = SourceWindow(parser.source())
        start = ctx.tell()
        node._value["data_offset"] = start - window.start
        body = bytes(ctx.peek(64))
        kind = body_kind(body)
        if kind is None:  # empty, all whitespace or a PARAMS prefix so far: wait (the SDK needs a body anyway)
            raise ctx.not_enough(len(body) + 1, len(body), "IMGDNN body")
        node._value["body"] = kind
        if kind in BODIES:
            module, key, name = BODIES[kind]
            cursor = ctx.reader().cursor()
            size = window.remaining(start)
            span = pparse.Range(cursor, size) if size is not None else pparse.Range.open_ended(cursor)
            extraction = pparse.BytesExtraction.for_reader(name, span, parent=node)
            root = pparse.default_registry().parser(module)()(extraction, key).new_result_root(parent=node)
            node._value["child"] = root
            ctx.queue(root, required=True)
        ctx._next_state(Complete)
        return pparse.ASCEND


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:64])
    if head[: len(MAGIC)] != MAGIC:
        return None
    version = parse_header(head)
    if version is None:
        return Match(Rank.MAGIC, "magic IMGDNN, header not in the 13-byte IR form", "IMGDNN (undocumented)")
    kind = body_kind(head[HEADER_LENGTH:]) or "unknown"
    return Match(Rank.STRUCTURE, f"IMGDNN IR header v{version[0]}.{version[1]}, {kind} body", LABEL)


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "imgdnn") -> None:
            super().__init__(source, id, ImgdnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(len(MAGIC))) == MAGIC

        @staticmethod
        def match_extension(fname: str) -> bool:
            return False  # .dnn, .json and params are all shared with other formats: content only

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"format": "imgdnn"}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label=LABEL, partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(ImgdnnState)
