"""Kendryte nncase models (``.kmodel``), versions 3 to 7. See docs/formats/FORMAT-kmodel.md.

Value layout of the root (result key ``kmodel``)::

    version, header: {...}, regions: [{kind: "trailing", ...}]
    V3/V4:  layers: [{type, offset, length}]; V4 also inputs, outputs, input_shapes, constants
    V5-V7:  modules: [{kind, version, offset, length, mempools, functions: [...], sections: [...]}]
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Header, KModelState

MODULE = "thirdparty.pparse.lazy.kmodel"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:32])
    if len(head) < 28:
        return None
    if head[:4] == b"LDMK":
        version = int.from_bytes(head[4:8], "little")
        if 4 <= version <= 7:
            return Match(Rank.STRUCTURE, f"magic LDMK v{version}", "Kendryte KModel")
        return None
    version, _, arch, layers, _, _, outputs = struct.unpack_from("<7I", head)
    if version == 3 and arch == 0 and 0 < layers and sample.suffix == ".kmodel":
        if sample.size is None or 28 + 8 * (layers + outputs) <= sample.size:
            return Match(Rank.STRUCTURE, "extension and V3 header", "Kendryte KModel")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "kmodel") -> None:
            super().__init__(source, id, KModelState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(4)) == b"LDMK"

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".kmodel")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="Kendryte KModel", default_load=LoadPolicy("lazy"), partial_ok=True),
    )
    registry.register_type(KModelState)
