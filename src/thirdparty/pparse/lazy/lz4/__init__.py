"""LZ4 frame files as a container (TASK-18.15).

Value layout::

    root (key "lz4"): {"first_frame": int (offset of the first LZ4 frame, after skippable frames),
                       "block_max": int, "payload_name": str}

The decoded payload is a child ``Derived`` extraction (codec ``lz4``, pure Python, open-ended
length). Only the contained data matters here: no frame or block nodes. Typical sources:
joblib files saved with ``compress="lz4"``, ``.lz4`` files.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.lz4 import meta
from thirdparty.pparse.lazy.lz4.container import Lz4Container
from thirdparty.pparse.lazy.lz4.state import Lz4ParsingStart, Lz4ParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.lz4"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(meta.EXTENSIONS)


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(1 << 12))
            kind, at = meta.first_frame(head)
            return kind == "frame" and meta.descriptor(head, at + 4) is not None


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[Lz4ParsingState] = Lz4ParsingStart
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "lz4") -> None:
            super().__init__(source, id, Lz4ParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.lz4") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """lz4: magic, a valid descriptor and header checksum (STRUCTURE); the legacy magic (MAGIC, not opened)."""
    head = sample.head
    kind, at = meta.first_frame(head)
    if kind == "legacy":
        return Match(Rank.MAGIC, "lz4 legacy frame (unsupported)", "lz4")
    if kind != "frame":
        return None
    desc = meta.descriptor(head, at + 4)
    if desc is None:
        return None
    skipped = f", after {at} bytes of skippable frames" if at else ""
    dictionary = ", needs a dictionary (unsupported)" if desc["dict_id"] else ""
    return Match(Rank.STRUCTURE, f"lz4 frame, {desc['block_max'] >> 10} KiB blocks{skipped}{dictionary}", "lz4")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="lz4",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
    container=Lz4Container(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the lz4 parser and its classes with ``registry``."""
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(Lz4ParsingState)
