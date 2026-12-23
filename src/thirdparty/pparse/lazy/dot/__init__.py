"""Graphviz DOT text graphs. See docs/formats/FORMAT-dot.md.

Value layout of the root (result key ``dot``)::

    {strict, directed, name, attributes: {},
     nodes: [{id, attributes}], edges: [{source, target, source_port, target_port, attributes}],
     subgraphs: [{name, parent, attributes, nodes: [id]}], regions: []}
"""

from __future__ import annotations

import re
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import DotState, Header

MODULE = "thirdparty.pparse.lazy.dot"
_TRIVIA = rb"(?:\s|//[^\n]*\n|/\*(?:[^*]|\*(?!/))*\*/|(?m:^)\#[^\n]*\n)*"
_HEADER = re.compile(
    rb"(?:\xef\xbb\xbf)?" + _TRIVIA + rb"(?:strict\b" + _TRIVIA + rb")?(?:di)?graph\b" + _TRIVIA
    + rb"""(?:"(?:[^"\\]|\\.)*"|<[^{]*>|[\w\x80-\xff.-]+)?""" + _TRIVIA + rb"\{",
    re.IGNORECASE | re.DOTALL,
)


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:64 * 1024])
    named = sample.suffix in (".dot", ".gv")
    if b"\0" not in head and _HEADER.match(head):
        return Match(Rank.STRUCTURE if named else Rank.MAGIC, "DOT graph header", "Graphviz DOT")
    if named and b"\0" not in head:  # ".dot" is also a Word template, which is binary
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "Graphviz DOT")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "dot") -> None:
            super().__init__(source, id, DotState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _HEADER.match(bytes(cursor.peek(4096))) is not None

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".dot", ".gv"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="Graphviz DOT", default_load=LoadPolicy("lazy"), partial_ok=True),
    )
    registry.register_type(DotState)
