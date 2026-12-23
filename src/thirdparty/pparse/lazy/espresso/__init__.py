"""Apple Espresso compiled networks (``.espresso.net`` / ``.shape`` / ``.weights``). See docs/formats/FORMAT-espresso.md.

Value layout of the root (result key ``espresso``), by ``kind``::

    net, shape:  {kind, json: Node, regions}          # a binary ``pbze`` net is one opaque region (LZFSE)
    weights:     {kind, count, blobs: [{key, offset, size, data: Node (UNLOADED)}], regions}
"""

from __future__ import annotations

import struct
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Compressed, Document, EspressoState, WeightsHeader

MODULE = "thirdparty.pparse.lazy.espresso"
KINDS = ("net", "shape", "weights")


def _table_fits(sample: ProbeInput) -> bool:
    head = bytes(sample.head)
    if len(head) < 8 or sample.size is None:
        return False
    count = int.from_bytes(head[:8], "little")
    end = 8 + 16 * count
    if not count or end > len(head):
        return False
    return end + sum(size for _key, size in struct.iter_unpack("<QQ", head[8:end])) == sample.size


def probe(sample: ProbeInput) -> Optional[Match]:
    name = sample.name.lower()
    if not name.endswith(tuple(".espresso." + kind for kind in KINDS)):
        return None
    kind = name.rsplit(".", 1)[1]
    head = bytes(sample.head[:4096])
    if kind == "weights":
        if _table_fits(sample):
            return Match(Rank.STRUCTURE, "Espresso blob table tiles the file", "Espresso weights", {"kind": kind})
    elif kind == "net":
        if head.startswith(b"pbze"):
            return Match(Rank.MAGIC, "pbze compressed Espresso net", "Espresso net", {"kind": kind})
        if head.lstrip().startswith(b"{") and b'"format_version"' in head:
            return Match(Rank.STRUCTURE, "Espresso net JSON keys", "Espresso net", {"kind": kind})
    elif head.lstrip().startswith(b"{") and b'"layer_shapes"' in head:
        return Match(Rank.STRUCTURE, "Espresso shape table", "Espresso shapes", {"kind": kind})
    return Match(Rank.EXTENSION, f"name .espresso.{kind}", f"Espresso {kind}", {"kind": kind})


@pparse.parser_factory(MODULE)
def configure_pparser(kind: Optional[str] = None, **kwargs: Any) -> Type[pparse.Parser]:
    """``kind``: ``net``, ``shape`` or ``weights``; default from the name, else from the first byte."""

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "espresso") -> None:
            super().__init__(source, id, EspressoState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(4)) == b"pbze"

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(tuple(".espresso." + k for k in KINDS))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            source = self.source()
            reader = source.open()
            what = kind
            if what is None:
                name = (source.name() or "").lower()
                what = next((k for k in KINDS if name.endswith("." + k)), None)
            head = bytes(reader.peek(4))
            if what is None:
                what = "net" if head.lstrip()[:1] == b"{" or head == b"pbze" else "weights"
            state = WeightsHeader if what == "weights" else Compressed if head == b"pbze" else Document
            return self.new_node(parent, reader=reader, value={"kind": what, "regions": []}, state=state)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``<stem>.espresso.net`` with its ``.weights`` and ``.shape`` siblings."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        if not path.lower().endswith(".espresso.net") or anchor.matches.get(MODULE) is None:
            continue
        stem = path[: -len("net")]
        members = {kind: stem + kind for kind in ("weights", "shape") if stem + kind in by_path}
        if "weights" in members:
            yield Claim(MODULE, path, members, options={"kind": "net"}, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Espresso network",
            supersedes=("thirdparty.pparse.lazy.json",),
            default_load=LoadPolicy("depth", max_depth=64),
            claim=claim,
        ),
    )
    registry.register_type(EspressoState)
