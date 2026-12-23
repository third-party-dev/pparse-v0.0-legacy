"""MegEngine graph dumps (``.mge``) and MegEngine Lite packed models. See docs/formats/FORMAT-megengine.md.

Value layout of the root (result key ``megengine``)::

    format: "fbs-v2" | "fbs-v1" | "packed"
    test_cases: int | None           # ``mgbtest0`` prefix
    buffer_offset, buffer_length
    model: Node | None               # flatbuffers parse (``Model`` or ``PackModel``); None for v1
    regions: [{kind, name, offset, length, evidence}]

Python pickles that share the extensions belong to the pickle parser.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Header, MegEngineState, PACKED, TEST, V1_MAGICS

MODULE = "thirdparty.pparse.lazy.megengine"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:32])
    if head.startswith(TEST) and head[20:24] == b"mgv2":
        return Match(Rank.STRUCTURE, "mgbtest0 prefix and mgv2 identifier", "MegEngine graph dump")
    if head[8:12] == b"mgv2":
        size = int.from_bytes(head[:4], "little")
        if 16 <= size and (sample.size is None or size + 4 <= sample.size):
            return Match(Rank.STRUCTURE, "size prefix and mgv2 identifier", "MegEngine graph dump")
    if head.startswith(PACKED):
        return Match(Rank.STRUCTURE, "packed_model tag", "MegEngine Lite packed model")
    if head[:4] in V1_MAGICS:
        return Match(Rank.MAGIC, f"magic {head[:4].decode()}", "MegEngine v1 graph dump")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "megengine") -> None:
            super().__init__(source, id, MegEngineState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(12))
            return head[8:] == b"mgv2" or head.startswith((TEST, PACKED) + V1_MAGICS)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".mge")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="MegEngine model", default_load=LoadPolicy("depth", max_depth=64), partial_ok=True),
    )
    registry.register_type(MegEngineState)
