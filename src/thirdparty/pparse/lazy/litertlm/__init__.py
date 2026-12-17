"""LiteRT-LM container with metadata and bounded section extractions."""

from __future__ import annotations

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import BLOCK_SIZE, HEADER, MAGIC, LiteRtLmHeader, LiteRtLmState

MODULE = "thirdparty.pparse.lazy.litertlm"


def probe(sample: ProbeInput) -> Match | None:
    if not sample.head.startswith(MAGIC):
        return None
    if len(sample.head) < HEADER.size:
        return Match(Rank.MAGIC, "LITERTLM magic, partial prefix", "LiteRT-LM")
    _, major, minor, patch, _, end = HEADER.unpack_from(sample.head)
    reason = f"LiteRT-LM v{major}.{minor}.{patch}"
    if (
        HEADER.size + 8 <= end <= BLOCK_SIZE
        and (sample.size is None or end <= sample.size)
        and len(sample.head) >= HEADER.size + 4
    ):
        (offset,) = struct.unpack_from("<I", sample.head, HEADER.size)
        if 4 <= offset <= end - HEADER.size - 4 and offset % 4 == 0:
            return Match(Rank.STRUCTURE, reason, "LiteRT-LM")
    return Match(Rank.MAGIC, reason, "LiteRT-LM")


@pparse.parser_factory(MODULE)
def configure_pparser() -> type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "litertlm") -> None:
            super().__init__(source, id, LiteRtLmState)

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith(".litertlm")

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(len(MAGIC))) == MAGIC

        def make_root_node(self, parent: pparse.Node | None = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=LiteRtLmHeader, value={})

    return Parser


class LiteRtLmChildren(Container):
    """Expose the payload extractions discovered by the parser to the scanner."""

    def entries(self, extraction):
        for child in extraction.children():
            name = child.name().rsplit("/", 1)[-1]
            if name.endswith(".flatbuffers"):
                continue
            if name.endswith(".json.zlib") and child.children():
                child = child.children()[0]
                name = child.name().rsplit("/", 1)[-1]
            yield EntryDesc(name, child.name(), child.open().final_length(), key=child)

    def sample(self, extraction, entry, head, tail):
        reader = entry.key.open()
        if isinstance(entry.key.provenance(), pparse.Derived):
            # Reading the tail of a derived tokenizer would inflate the whole JSON.
            return ProbeInput(entry.name, entry.path, entry.size, reader.peek(head), container=MODULE)
        return sample_reader(entry.name, entry.path, reader, entry.size, head, tail, MODULE)

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError(f"{entry.name} exceeds {max_bytes} bytes")
        return bytes(entry.key.open().peek(entry.size))

    def open_entry(self, extraction, entry):
        return entry.key


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="LiteRT-LM",
    partial_ok=True,
    container=LiteRtLmChildren(),
    default_load=LoadPolicy("depth", max_depth=32, max_nodes=100_000),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(LiteRtLmState)
