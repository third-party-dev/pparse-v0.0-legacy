"""Schema-free reader for Protocol Buffers text format."""

from __future__ import annotations

import codecs
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.protobuf_text.lex import probe_text
from thirdparty.pparse.lazy.protobuf_text.state import TextContext, TextParsingStart, TextParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.protobuf_text"
SUFFIXES = (".pbtxt", ".prototxt", ".nntxt")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        CONTEXT_CLASS = TextContext

        def __init__(self, source: pparse.Extraction, id: str = "protobuf_text") -> None:
            super().__init__(source, id, TextParsingState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(SUFFIXES)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value=[], state=TextParsingStart)

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.pbtxt") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    if b"\0" in head:
        return None
    named = sample.suffix in SUFFIXES
    try:
        # A probe window can end partway through a UTF-8 character.
        codecs.getincrementaldecoder("utf-8")().decode(head, final=sample.size == len(head))
    except UnicodeDecodeError:
        return None
    if probe_text(head, named):
        return Match(Rank.STRUCTURE, "protobuf text field syntax", "Protobuf text")
    if named and all(byte >= 32 or byte in b"\t\r\n\v\f" for byte in head):
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "Protobuf text")
    return None


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="Protobuf text",
    default_load=LoadPolicy("full", max_nodes=1_000_000),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(TextContext)
    registry.register_type(TextParsingState)
