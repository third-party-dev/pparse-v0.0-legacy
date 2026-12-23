"""NVIDIA UFF (``uff.MetaGraph``), binary or protobuf text. See docs/formats/FORMAT-uff.md.

Value layout of the root (result key ``uff``): ``{format: "binary" | "text", model: Node, regions}``, where
``model`` is the lazy/protobuf or lazy/protobuf_text tree of the whole file.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Start, UffState

MODULE = "thirdparty.pparse.lazy.uff"


def _binary_start(head: bytes) -> bool:
    """``version``, ``descriptor_core_version`` (both small varints), then a descriptor."""
    return head[:1] == b"\x08" and head[2:3] == b"\x10" and head[4:5] == b"\x1a" and head[6:7] == b"\x0a"


def _text_start(head: bytes) -> bool:
    return head.startswith(b"version:") and b"descriptor_core_version:" in head


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:256])
    if _binary_start(head):
        return Match(Rank.STRUCTURE, "uff.MetaGraph versions and descriptor", "UFF graph")
    if _text_start(head):
        return Match(Rank.STRUCTURE, "uff.MetaGraph text fields", "UFF graph")
    if sample.suffix == ".uff":
        return Match(Rank.EXTENSION, "extension .uff", "UFF graph")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "uff") -> None:
            super().__init__(source, id, UffState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(256))
            return _binary_start(head) or _text_start(head)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".uff", ".uff.txt"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="UFF graph",
            supersedes=("thirdparty.pparse.lazy.protobuf_text",),
            default_load=LoadPolicy("full"),
        ),
    )
    registry.register_type(UffState)
