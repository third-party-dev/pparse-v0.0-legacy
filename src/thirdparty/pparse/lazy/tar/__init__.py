"""Progressive tar parser (PLAN-tar). Never uses Python's ``tarfile``.

Dialects: v7, ustar, GNU (long names/links, base-256, old sparse, ``V``/``M``/``D``)
and POSIX pax (``x``/``g`` records, sparse 0.0/0.1/1.0).

Value layout::

    root (key "tar"): {"entries": [Node], "globals": {...}, "end": {"offset", "zero_blocks"} | None,
                       "dialect": "v7"|"ustar"|"gnu"|"pax"|"mixed"|None, "recovered": [...],
                       "zero_run": int, "pending": {...metadata for the next entry...}}
    entry: {"index", "header_offset", "data_offset", "header", "path", "linkpath", "type", "typeflag",
            "size", "mode", "uid", "gid", "uname", "gname", "mtime", "pax", "gnu_long", "sparse",
            "data_child": int | None, "status": "complete" | "partial"}

``data_child`` indexes ``extraction.children()``: the member's bytes, a ``Slice`` of the
tar (``Spliced`` with zero holes for sparse files). Member data is never read while parsing.

Options: ``recover`` (resynchronise after a bad header), ``max_meta`` (largest pax/GNU metadata body).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar import meta
from thirdparty.pparse.lazy.tar.container import TarContainer
from thirdparty.pparse.lazy.tar.state import TarParsingNext, TarParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank


@pparse.parser_factory("thirdparty.pparse.lazy.tar")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    recover_opt = bool(kwargs.get("recover", False))
    max_meta_opt = int(kwargs.get("max_meta", meta.MAX_META))

    class Parser(pparse.Parser):
        recover = recover_opt
        max_meta = max_meta_opt


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".tar")


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            block = cursor.peek(meta.BLOCK)
            return len(block) == meta.BLOCK and block[257:262] == b"ustar" and meta.checksum_ok(block)


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[TarParsingState] = TarParsingNext
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "tar") -> None:
            super().__init__(source, id, TarParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.tar") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """tar: a valid checksum plus ustar magic (STRUCTURE), or octal fields and a ``.tar`` suffix (MAGIC)."""
    block = sample.head[: meta.BLOCK]
    if len(block) < meta.BLOCK or not meta.checksum_ok(block) or not any(block):
        return None
    if block[257:262] == b"ustar":
        return Match(Rank.STRUCTURE, "ustar magic and valid checksum", "tar archive")
    octal = all(meta.is_octal_field(block[a:b]) for a, b in ((100, 108), (108, 116), (116, 124), (124, 136)))
    if octal and sample.suffix == ".tar" and block[0:1].isalnum() or (octal and block[:1] in (b".", b"/")):
        return Match(Rank.MAGIC, "valid checksum and octal fields", "tar archive")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.tar",
    probe=probe,
    label="tar archive",
    default_load=LoadPolicy("lazy"),
    partial_ok=False,
    container=TarContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the tar parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.tar", configure_pparser, INFO)
    registry.register_type(TarParsingState)
