"""Bare zlib streams (RFC 1950) as a container (TASK-18.13).

Value layout::

    root (key "zlib"): {"window_bits": int, "payload_name": str,
                        "stream_end": Node (loaded on demand): {"stream_length", "payload_length",
                                                                "trailing_bytes", "trailing_kind"}}

The decoded payload is a child ``Derived`` extraction (codec ``zlib``, open-ended length). Only
the contained data matters here: no DEFLATE framing is parsed. Typical sources: joblib files
saved with ``compress=<level>``, ``.z`` files, zlib streams written by other tools.

Identification: the 2-byte header alone is weak (about 1 in 31 random byte pairs after an
``x`` pass the check bits), so ``probe`` confirms by decoding the start of the stream
(``meta.head_decodes``): the stream must end inside the sample with a valid Adler-32, or the
whole sample (at least 4 KiB of a larger file) must decode without error.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zlib import meta
from thirdparty.pparse.lazy.zlib.container import ZlibContainer
from thirdparty.pparse.lazy.zlib.state import ZlibParsingStart, ZlibParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.zlib"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(meta.EXTENSIONS)


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return meta.looks_like_header(bytes(cursor.peek(meta.HEADER_LEN)))


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[ZlibParsingState] = ZlibParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "zlib") -> None:
            super().__init__(source, id, ZlibParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.z") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """zlib: a header whose stream decodes (STRUCTURE); a header and a ``.z``/``.zz``/``.zlib`` name (MAGIC)."""
    head = sample.head
    if not meta.looks_like_header(head):
        return None
    suffix = (sample.suffix or "").lower() in meta.EXTENSIONS
    if meta.needs_dictionary(head):
        return Match(Rank.MAGIC, "zlib header with a preset dictionary (cannot be decoded)", "zlib") if suffix else None
    whole = sample.size is not None and sample.size <= len(head)
    decodes = meta.head_decodes(head, whole)
    if decodes:
        return Match(Rank.STRUCTURE, f"zlib header ({(head[0] >> 4) + 8}-bit window) and a stream that decodes", "zlib")
    if not suffix:
        return None
    why = "does not decode" if decodes is False else "not confirmed by decoding"
    return Match(Rank.MAGIC, f"zlib header and suffix (stream {why})", "zlib")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="zlib",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    container=ZlibContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the zlib parser and its classes with ``registry``."""
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(ZlibParsingState)
