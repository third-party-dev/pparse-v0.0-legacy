"""Progressive xz / lzma parser (PLAN-xz).

Value layout::

    root (key "xz"): {"format": "xz" | "lzma-alone", "streams": [stream 0], "payload_name": str,
                      "layout_source": "walk", (lzma-alone: "props", "uncompressed_size")}
    stream: {"number", "offset", "check_type", "check", "flags", "blocks": Node,
             "index": {"records", "crc_ok", "matches"} | None,
             "footer": {"backward_size", "flags_match", "crc_ok", "size_matches"} | None,
             "padding", "next": Node | None, "trailing_bytes", "trailing_kind"}
    blocks (loaded on demand): [{"index", "offset", "header_size", "filters", "comp_size", "uncomp_size",
                                  "unpadded_size", "out_offset", "check": {"type", "ok"}, "span",
                                  "status": "complete" | "unsupported-filter"}, ...]

The layout is a front walk (every format is read from start to finish); the index only verifies it.
The decoded payload is a child ``Derived`` extraction (codec ``xz`` or ``lzma-alone``).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xz import meta
from thirdparty.pparse.lazy.xz.container import XzContainer
from thirdparty.pparse.lazy.xz.state import XzParsingStart, XzParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank


@pparse.parser_factory("thirdparty.pparse.lazy.xz")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".xz", ".txz", ".lzma", ".tlz"))


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(meta.MAGIC)) == meta.MAGIC


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[XzParsingState] = XzParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "xz") -> None:
            super().__init__(source, id, XzParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.xz") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """xz: magic and a valid flags CRC (STRUCTURE). ``.lzma``: a plausible 13-byte header and the suffix (MAGIC)."""
    head = sample.head
    if head[:6] == meta.MAGIC:
        try:
            meta.parse_stream_header(head[: meta.STREAM_HEADER_LEN]) if len(head) >= meta.STREAM_HEADER_LEN else None
        except pparse.UnsupportedFormatException:
            return None
        return Match(Rank.STRUCTURE if len(head) >= meta.STREAM_HEADER_LEN else Rank.MAGIC, "xz stream header", "xz")
    if sample.suffix in (".lzma", ".tlz") and meta.alone_header(head) is not None:
        return Match(Rank.MAGIC, "plausible LZMA_Alone header and suffix", "lzma")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.xz",
    probe=probe,
    label="xz / lzma",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    container=XzContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the xz parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.xz", configure_pparser, INFO)
    registry.register_type(XzParsingState)
