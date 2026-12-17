"""MPEG neural network coding (ISO/IEC 15938-17, "NNR"): a stream of size-prefixed, bit-packed units.

Layout: docs/formats/FORMAT-nnr.md. Unit headers are parsed; DeepCABAC payloads stay opaque. Samsung's
``.nnc`` container shares the extension and is another format (``lazy/nnc``).
"""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from . import meta
from .state import NnrState, NnrUnit

MODULE = "thirdparty.pparse.lazy.nnr"
LABEL = "MPEG NNR bitstream"
EXTENSIONS = (".nnc", ".nctm")


def walk(head: bytes) -> int:
    """How many units chain from the start of ``head`` under the framing rules; 0 when a rule breaks."""
    at = count = 0
    while at + 2 <= len(head):
        width = 4 if head[at] & 0x80 else 2
        if at + width + 1 > len(head):
            break
        size = int.from_bytes(head[at : at + width], "big") & ((1 << (8 * width - 1)) - 1)
        kind = head[at + width] >> 2
        if size < width + 1 or (width == 4 and size < meta.LONG_SIZE_MIN) or kind > meta.AGG:
            return 0
        if count == 0 and (size != 4 or kind != meta.STR):
            return 0
        if count == 1 and kind != meta.MPS:
            return 0
        count += 1
        at += size
    return count


def probe(sample: ProbeInput) -> Match | None:
    head = sample.head
    started = len(head) >= 4 and head[:3] == meta.START and head[3] in meta.PROFILES
    if not started:
        return Match(Rank.EXTENSION, "extension .nctm", LABEL) if sample.suffix == ".nctm" else None
    if walk(head) >= 3:
        rank = Rank.STRUCTURE if sample.suffix in EXTENSIONS else Rank.MAGIC
        return Match(rank, f"NNR unit stream, profile {head[3]}", LABEL)
    if sample.suffix in EXTENSIONS:
        return Match(Rank.EXTENSION, f"start unit, profile {head[3]}", LABEL)
    return None


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "nnr") -> None:
            super().__init__(source, id, NnrState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith(EXTENSIONS)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(4))
            return len(head) == 4 and head[:3] == meta.START and head[3] in meta.PROFILES

        def make_root_node(self, parent: pparse.Node | None = None) -> pparse.Node:
            value = {
                "profile": None, "indexed_reference": 0, "parent_signalling": 0, "units": [], "pending": None,
                "opaque_suffix": None, "problems": [],
            }
            return self.new_node(parent, reader=self.source().open(), state=NnrUnit, value=value)

    return Parser


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label=LABEL,
    partial_ok=True,
    default_load=LoadPolicy("depth", max_depth=8, max_nodes=16),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(NnrState)
