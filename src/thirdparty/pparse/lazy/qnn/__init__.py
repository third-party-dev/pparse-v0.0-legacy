"""Qualcomm QNN: converter ``*_net.json`` graphs and context binaries. See docs/formats/FORMAT-qnn.md.

Value layout of the root (result key ``qnn``), by ``kind``::

    net:      {kind, json: Node, regions}
    context:  {kind, signature: bytes, wrapper: {signature, size} (ExecuTorch only), regions}

A context binary has no published layout: everything after its 16 signature bytes is one opaque region.
The weights companion of a net is an ordinary tar, parsed by ``lazy/tar``; the view reads it.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import EXECUTORCH_MAGIC, SIGNATURES, QnnState, Start

MODULE = "thirdparty.pparse.lazy.qnn"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    if head.lstrip()[:1] == b"{":
        if b'"model.cpp"' in head and (b'"model.bin"' in head or b'"graph"' in head):
            return Match(Rank.STRUCTURE, 'JSON keys "model.cpp"', "QNN converter graph")
        return None
    name = sample.name.lower()
    if head[:16] in SIGNATURES and len(head) > 16 and name.endswith((".bin", ".serialized")):
        return Match(Rank.MAGIC, "QNN context binary signature", "QNN context binary")
    if head[:4] == EXECUTORCH_MAGIC and head[256:272] in SIGNATURES:
        return Match(Rank.STRUCTURE, "ExecuTorch wrapper around a QNN context", "QNN context binary")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "qnn") -> None:
            super().__init__(source, id, QnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(16)) in SIGNATURES

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith("_net.json")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``<m>_net.json`` with the weights tar ``<m>.bin``."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        if not path.lower().endswith("_net.json") or anchor.matches.get(MODULE) is None:
            continue
        weights = path[: -len("_net.json")] + ".bin"
        if weights in by_path:
            yield Claim(MODULE, path, {"weights": weights}, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Qualcomm QNN",
            supersedes=("thirdparty.pparse.lazy.json",),
            default_load=LoadPolicy("depth", max_depth=64),
            claim=claim,
        ),
    )
    registry.register_type(QnnState)
