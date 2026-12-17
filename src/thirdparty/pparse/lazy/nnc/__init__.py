"""Samsung .nnc ("NN Container"): optional NNC3 wrapper, ENNC FlatBuffer and NCP program.

Layout: docs/formats/FORMAT-nnc.md. The MPEG bitstream with the same extension is another format.
"""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import tflite_version
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from . import meta
from .state import NncHeader, NncState

MODULE = "thirdparty.pparse.lazy.nnc"
LABEL = "Samsung NNC model"


def probe(sample: ProbeInput) -> Match | None:
    head = sample.head
    if head[:4] == meta.WRAPPER_MAGIC:
        reason = "NNC3 magic"
        if len(head) >= 8:
            reason += f", version {struct.unpack_from('<I', head, 4)[0]}"
        at = meta.FLATBUFFER_OFFSET
        if (
            len(head) >= at + 8
            and struct.unpack_from("<I", head, 8)[0] == at
            and head[at + 4 : at + 8] == meta.IDENTIFIER
        ):
            return Match(Rank.STRUCTURE, reason, LABEL)
        return Match(Rank.MAGIC, reason, LABEL)
    if head[4:8] == meta.IDENTIFIER:
        root = struct.unpack_from("<I", head)[0]
        version = tflite_version(head)  # Model.version is vtable slot 0, as in TFLite
        reason = "file identifier ENNC" + (f", Model.version {version}" if version is not None else "")
        plausible = root >= 8 and not root % 4 and (sample.size is None or root + 4 <= sample.size)
        return Match(Rank.STRUCTURE if plausible else Rank.MAGIC, reason, LABEL)
    if sample.suffix == ".nnc":
        return Match(Rank.EXTENSION, "extension .nnc", LABEL)
    return None


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "nnc") -> None:
            super().__init__(source, id, NncState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith(".nnc")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(8))
            return head[:4] == meta.WRAPPER_MAGIC or head[4:8] == meta.IDENTIFIER

        def make_root_node(self, parent: pparse.Node | None = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=NncHeader, value={})

    return Parser


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label=LABEL,
    partial_ok=True,
    default_load=LoadPolicy("depth", max_depth=32, max_nodes=100_000),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(NncState)
