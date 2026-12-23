"""OpenVINO IR (``.xml`` topology + headerless ``.bin`` weights). See docs/formats/FORMAT-openvino.md.

Value layout of the root (result key ``openvino``)::

    {format, xml: Node (the ``lazy/xml`` tree), version: str, name: str | None, regions: []}

The ``.bin`` has no structure of its own (the XML addresses it), so it is not parsed; the view reads it.
Compiled ``.blob`` files are a different, plugin-specific format and are not handled.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Document, OpenVinoState

MODULE = "thirdparty.pparse.lazy.openvino"
_ROOT = re.compile(rb'\A(?:\xef\xbb\xbf)?\s*(?:<\?xml[^>]*\?>\s*)?(?:<!--.*?-->\s*)*<net\s([^>]*)>', re.DOTALL)
_VERSION = re.compile(rb'(?:^|\s)version\s*=\s*"(\d+)"')


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    root = _ROOT.match(head)
    version = _VERSION.search(root.group(1)) if root else None
    if not version or b"<layers" not in head:
        return None
    number = version.group(1).decode()
    rank = Rank.STRUCTURE if number in ("10", "11") else Rank.MAGIC
    return Match(rank, f"OpenVINO IR <net version={number}>", "OpenVINO IR")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "openvino") -> None:
            super().__init__(source, id, OpenVinoState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _ROOT.match(bytes(cursor.peek(256))) is not None

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".xml")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"format": "openvino"}, state=Document)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``<stem>.xml`` identified as IR, with ``<stem>.bin`` beside it."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        match = anchor.matches.get(MODULE)
        weights = path[: -len("xml")] + "bin"
        if match is not None and path.lower().endswith(".xml") and weights in by_path:
            yield Claim(MODULE, path, {"bin": weights}, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="OpenVINO IR",
            supersedes=("thirdparty.pparse.lazy.xml",),
            default_load=LoadPolicy("depth", max_depth=64),
            claim=claim,
        ),
    )
    registry.register_type(OpenVinoState)
