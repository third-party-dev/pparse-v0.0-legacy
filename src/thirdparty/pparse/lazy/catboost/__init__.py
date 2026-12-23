"""CatBoost native models (``.cbm``). See docs/formats/FORMAT-catboost.md.

Value layout of the root (result key ``catboost``)::

    format, core_offset, core_size,
    core: Node          # flatbuffers ``NCatBoostFbs.TModelCore`` over its own child extraction
    part_ids: [str], ctr_tables: [Node]   # flatbuffers ``TCtrValueTable``, one child extraction each
    regions: [{kind: "opaque", name, offset, length, evidence}]   # text/embedding parts
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import CatBoostState, Header, MAGIC

MODULE = "thirdparty.pparse.lazy.catboost"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:12])
    if not head.startswith(MAGIC):
        return None
    if len(head) < 8:
        return Match(Rank.MAGIC, "magic CBM1", "CatBoost model")
    size = int.from_bytes(head[4:8], "little")
    if size != 0xFFFFFFFF and sample.size is not None and 8 + size > sample.size:
        return Match(Rank.MAGIC, "magic CBM1, core size beyond the file", "CatBoost model")
    return Match(Rank.STRUCTURE, "magic CBM1 and core size", "CatBoost model")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "catboost") -> None:
            super().__init__(source, id, CatBoostState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(4)) == MAGIC

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".cbm")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"format": "catboost"}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="CatBoost model", default_load=LoadPolicy("depth", max_depth=64), partial_ok=True),
    )
    registry.register_type(CatBoostState)
