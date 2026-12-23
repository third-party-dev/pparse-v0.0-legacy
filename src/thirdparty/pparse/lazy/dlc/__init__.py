"""Qualcomm Deep Learning Containers (SNPE / QAIRT ``.dlc``). See docs/formats/FORMAT-dlc.md.

A ``.dlc`` is a ZIP of ``dlc.metadata``, ``model`` and ``model.params``; the two binary members are an
8-byte header and a FlatBuffers buffer (or, in old files, the bare buffer).

Value layout of the root (result key ``dlc``)::

    kind: "archive"
        zip: Node, members: {name: {name, child, size}}
        parts: {"model": Node, "model.params": Node}     # each a root of kind "member"
    kind: "member"
        identifier: "NETD" | "NETP" | "NR64", major, minor, header: 0 | 8
        tables: Node | None                               # flatbuffers root
        params: Node                                      # NR64 only: the nested NETP
    regions: [{kind, name, offset, length, evidence}]
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import DlcState, Start, signature

MODULE = "thirdparty.pparse.lazy.dlc"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    if head.startswith(b"PK\x03\x04"):
        if b"dlc.metadata" in head[:128]:
            return Match(Rank.STRUCTURE, "zip starting with dlc.metadata", "SNPE/QAIRT DLC")
        if sample.suffix == ".dlc":
            return Match(Rank.MAGIC, "dlc name on a zip", "SNPE/QAIRT DLC")
        return None
    found = signature(head)
    if found and found["identifier"]:
        version = f", v{found['major']}" if found["header"] else ""
        rank = Rank.STRUCTURE if found["header"] else Rank.MAGIC
        return Match(rank, f"{found['identifier']} member{version}", "SNPE/QAIRT DLC member")
    if found and found["major"] == 2:
        return Match(Rank.MAGIC, "DLC v2 header", "SNPE DLC v2 member")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "dlc") -> None:
            super().__init__(source, id, DlcState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(2)) == b"\xd5\x0a"

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".dlc")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"regions": []}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE, probe=probe, label="SNPE/QAIRT DLC", supersedes=("thirdparty.pparse.lazy.zip",),
            default_load=LoadPolicy("depth", max_depth=64), partial_ok=True,
        ),
    )
    registry.register_type(DlcState)
