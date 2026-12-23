"""MindSpore Lite models (``.ms``) and their weight files (``.msw``). See docs/formats/FORMAT-mslite.md.

Value layout of the root (result key ``mslite``)::

    format: "MSL0" | "MSL1" | "MSL2" | "encrypted" | "msw"
    model: Node                       # MSL0..2: a flatbuffers parse of mindspore.schema.MetaGraph
    chunks: [{offset, tag, iv, cipher_offset, cipher_length}]     # encrypted
    regions: [{kind, name, offset, length, evidence}]             # encrypted, msw

Offsets are relative to the start of the file. The schema follows the file identifier: the operator union was
renumbered between ``MSL1`` and ``MSL2``.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import root_framing
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Header, MsliteState, encrypted_framing, identify

MODULE = "thirdparty.pparse.lazy.mslite"
VERSION_TEXT = b"MindSpore Lite "


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    kind = identify(head[:8])
    if kind in ("MSL1", "MSL2"):
        rank = Rank.STRUCTURE if root_framing(head, sample.size) else Rank.MAGIC
        return Match(rank, f"file identifier {kind}", "MindSpore Lite model")
    if kind == "encrypted":
        rank = Rank.STRUCTURE if encrypted_framing(head) else Rank.MAGIC
        return Match(rank, "encryption chunk magic 0x7f3a5ed8", "encrypted MindSpore Lite model")
    if kind == "msw":
        if len(head) >= 4096 and not any(head[4:4096]):
            return Match(Rank.STRUCTURE, "weight file magic and 4096-byte head", "MindSpore Lite weights")
        return Match(Rank.EXTENSION, "weight file magic and name", "MindSpore Lite weights") if sample.suffix == ".msw" else None
    if sample.suffix == ".ms" and root_framing(head, sample.size):
        # MSL0 has no identifier. Its builder writes the version string last, so it closes the file.
        if VERSION_TEXT in (sample.tail or head)[-64:]:
            return Match(Rank.STRUCTURE, "FlatBuffers root + trailing producer string", "MindSpore Lite model (no identifier)")
        return Match(Rank.EXTENSION, "extension .ms + FlatBuffers root", "MindSpore Lite model (no identifier)")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "mslite") -> None:
            super().__init__(source, id, MsliteState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return identify(bytes(cursor.peek(8))) is not None

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".ms", ".msw"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``<stem>.ms`` with ``<stem>.msw`` beside it (the converter names the weight file after the model)."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        if anchor.matches.get(MODULE) is not None and path.lower().endswith(".ms") and path + "w" in by_path:
            yield Claim(MODULE, path, {"msw": path + "w"}, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE, probe=probe, label="MindSpore Lite model", default_load=LoadPolicy("depth", max_depth=64), partial_ok=True,
            claim=claim,
        ),
    )
    registry.register_type(MsliteState)
