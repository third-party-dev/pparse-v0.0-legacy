"""Microsoft Cognitive Toolkit models. See docs/formats/FORMAT-cntk.md.

Two unrelated layouts share the name. v2 (``Function.save``) is a ``CNTK.proto.Dictionary``; v1 (BrainScript)
is a stream of UTF-16 marker strings and records. Value layout of the root (result key ``cntk``):
``{format: "v2" | "v1", model: Node (v2), version, node_count, matrices, relations, groups, regions}``.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import KTNC_MAGIC, V1_MAGIC, CntkState, Start

MODULE = "thirdparty.pparse.lazy.cntk"


def _v2_start(head: bytes) -> bool:
    """A Dictionary whose first map entry is one every saved CNTK function has."""
    at = 2 if head[:1] == b"\x08" else 0
    if head[at : at + 1] != b"\x12":
        return False
    return any(key in head[at : at + 16] for key in (b"\x0a\x07version\x12", b"\x0a\x13primitive_functions\x12"))


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:64])
    if head.startswith(V1_MAGIC):
        return Match(Rank.MAGIC, "magic BCN (CNTK v1)", "CNTK model")
    if head.startswith(KTNC_MAGIC):
        return Match(Rank.MAGIC, "magic ktnc (CNTK v2, large)", "CNTK model")
    if _v2_start(head):
        return Match(Rank.STRUCTURE, "CNTK v2 Dictionary", "CNTK model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "cntk") -> None:
            super().__init__(source, id, CntkState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(32))
            return head.startswith((V1_MAGIC, KTNC_MAGIC)) or _v2_start(head)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".cmf", ".dnn"))  # .model is shared

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="CNTK model", default_load=LoadPolicy("full")),
    )
    registry.register_type(CntkState)
