"""Progressive bzip2 parser (PLAN-bzip2).

Value layout::

    root (key "bzip2"): {"streams": [stream 0], "payload_name": str}
    stream: {"index", "offset", "level", "blocks": Node, "eos": {"bit_offset", "combined_crc", "crc_ok"} | None,
             "next": Node | None, "trailing_bytes", "trailing_kind"}
    blocks (loaded on demand): [{"index", "bit_offset", "bit_length", "crc", "randomised",
                                  "out_offset", "out_length", "status": "complete" | "partial"}, ...]

The decoded payload is a child ``Derived`` extraction (codec ``bzip2``, open-ended length). Blocks
are found by a bit-level magic search and decoded one at a time on request (``view.bzip2``).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bzip2 import meta
from thirdparty.pparse.lazy.bzip2.container import Bzip2Container
from thirdparty.pparse.lazy.bzip2.state import Bzip2ParsingStart, Bzip2ParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank


@pparse.parser_factory("thirdparty.pparse.lazy.bzip2")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".bz2", ".tbz", ".tbz2", ".tb2"))


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return meta.looks_like_header(cursor.peek(meta.HEADER_LEN))


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[Bzip2ParsingState] = Bzip2ParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "bzip2") -> None:
            super().__init__(source, id, Bzip2ParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.bz2") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """bzip2: ``BZh1``-``BZh9`` then a block or end-of-stream magic (STRUCTURE), or just ``BZh``+digit (MAGIC)."""
    head = sample.head
    if not meta.looks_like_header(head):
        return None
    if head[4:10] in (b"\x31\x41\x59\x26\x53\x59", b"\x17\x72\x45\x38\x50\x90"):
        return Match(Rank.STRUCTURE, "bzip2 header and block magic", "bzip2")
    return Match(Rank.MAGIC, "bzip2 magic", "bzip2")


INFO = ParserInfo(
    "thirdparty.pparse.lazy.bzip2",
    probe=probe,
    label="bzip2",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    container=Bzip2Container(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the bzip2 parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.bzip2", configure_pparser, INFO)
    registry.register_type(Bzip2ParsingState)
