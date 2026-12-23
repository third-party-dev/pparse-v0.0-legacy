"""Imagination IMGDNN compiled networks: identification only (docs/formats/FORMAT-imgdnn.md).

The layout is undocumented and no sample has been read; a file that starts with ASCII ``IMGDNN`` is recognised and
kept as one opaque region. Value of the root (result key ``imgdnn``)::

    format: "imgdnn", data_offset: 0     # the view maps [data_offset, end of file) as one opaque region
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.imgdnn"
MAGIC = b"IMGDNN"  # Netron imgdnn.js; E1 (no sample)
LABEL = "IMGDNN (undocumented)"


class ImgdnnState(pparse.State):
    """Base class of IMGDNN parser states."""


class Complete(ImgdnnState, pparse.CompleteState):
    """Terminal state."""


class Whole(ImgdnnState):
    """Check the magic, then step over the whole file as one opaque region."""

    def parse_data(self, node: pparse.Node) -> object:
        ctx = node.ctx()
        if bytes(ctx.peek_exact(len(MAGIC), "IMGDNN magic")) != MAGIC:
            raise pparse.UnsupportedFormatException("no IMGDNN magic")
        window = SourceWindow(ctx.parser().source())
        length = window.remaining(ctx.tell())
        if length is None:
            raise ctx.not_enough(len(MAGIC) + 1, len(MAGIC), "IMGDNN length")
        # only the start is kept: the length is the extraction's, read by the view (a cut file may grow on resume)
        node._value["data_offset"] = ctx.tell() - window.start
        ctx.skip(length)
        ctx._next_state(Complete)
        return pparse.ASCEND


def probe(sample: ProbeInput) -> Optional[Match]:
    if bytes(sample.head[: len(MAGIC)]) == MAGIC:
        return Match(Rank.MAGIC, "magic IMGDNN", LABEL)
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "imgdnn") -> None:
            super().__init__(source, id, ImgdnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(len(MAGIC))) == MAGIC

        @staticmethod
        def match_extension(fname: str) -> bool:
            return False  # .dnn is shared with SnapML, CNTK and TensorRT: content only

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"format": "imgdnn"}, state=Whole)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, ParserInfo(MODULE, probe=probe, label=LABEL, partial_ok=True))
    registry.register_type(ImgdnnState)
