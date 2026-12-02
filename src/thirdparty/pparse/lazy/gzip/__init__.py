"""Progressive gzip (RFC 1952) parser (PLAN-gzip).

Value layout::

    root (key "gzip"): {"members": [member 0], "bgzf": bool, "payload_name": str}
    member: {"index", "offset", "flags", "mtime", "xfl", "os", "os_name", "extra", "bsize",
             "name", "comment", "header_crc16", "header_crc_ok", "data_offset", "out_offset",
             "comp_length", "out_length", "crc32", "isize", "crc_ok", "next": Node}
    next (loaded on demand): {"member": Node | None, "trailing_bytes", "trailing_kind"}

The decompressed payload is a child ``Derived`` extraction (codec ``gzip``,
open-ended length) of the gzip extraction. Members after the first are found
lazily through the ``next`` chain (see ``view.gzip``).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gzip import meta
from thirdparty.pparse.lazy.gzip.container import GzipContainer
from thirdparty.pparse.lazy.gzip.state import GzipParsingStart, GzipParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank


@pparse.parser_factory("thirdparty.pparse.lazy.gzip")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".gz", ".tgz", ".taz"))


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(meta.MAGIC)) == meta.MAGIC


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[GzipParsingState] = GzipParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "gzip") -> None:
            super().__init__(source, id, GzipParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.gz") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """gzip: ``1f 8b 08`` with reserved flags clear (MAGIC); a plausible header too (STRUCTURE)."""
    head = sample.head
    if head[:3] != meta.MAGIC or (len(head) > 3 and head[3] & meta.RESERVED):
        return None
    if meta.looks_like_header(head):
        flags_extra = head[3] & meta.FEXTRA
        label = "gzip"
        if flags_extra and len(head) >= 18 and head[12:14] == b"BC":
            label = "BGZF (blocked gzip)"
        return Match(Rank.STRUCTURE, "gzip member header", label)
    return Match(Rank.MAGIC, "gzip magic", "gzip")


INFO = ParserInfo(
    "thirdparty.pparse.lazy.gzip",
    probe=probe,
    label="gzip",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    container=GzipContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the gzip parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.gzip", configure_pparser, INFO)
    registry.register_type(GzipParsingState)
