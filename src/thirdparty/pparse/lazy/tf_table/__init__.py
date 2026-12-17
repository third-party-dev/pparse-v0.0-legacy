"""LevelDB-style sorted-string tables, including TensorFlow checkpoint indexes."""

from __future__ import annotations

import io
from typing import Any, Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tf_table import layout
from thirdparty.pparse.lazy.tf_table.state import TfTableFooter, TfTableState
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.tf_table"


def probe(sample: ProbeInput) -> Match | None:
    size = sample.size
    if size is None or size < layout.FOOTER:
        return None
    if len(sample.head) >= size:
        raw = sample.head[size - layout.FOOTER:size]
    elif len(sample.tail) >= layout.FOOTER:
        raw = sample.tail[-layout.FOOTER:]
    elif sample.read_at is not None:
        raw = sample.read_at(size - layout.FOOTER, layout.FOOTER)
    else:
        return None
    if len(raw) != layout.FOOTER or raw[-8:] != layout.MAGIC:
        return None
    try:
        layout.footer(raw, size)
    except ValueError:
        return Match(Rank.MAGIC, "sorted-string table footer signature", "sorted-string table")
    return Match(Rank.STRUCTURE, "sorted-string table footer and bounded block handles", "sorted-string table")


@pparse.parser_factory(MODULE)
def configure_pparser(max_block_bytes: int = layout.MAX_BLOCK) -> type[pparse.Parser]:
    if not 0 <= max_block_bytes <= layout.MAX_BLOCK:
        raise ValueError(f"max_block_bytes must lie in [0, {layout.MAX_BLOCK}]")

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tf_table") -> None:
            super().__init__(source, id, TfTableState)
            self.max_block_bytes = max_block_bytes

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith((".index", ".ckpt", ".sst", ".ldb"))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            reader = cursor if isinstance(cursor, pparse.Range) else pparse.Range.open_ended(cursor)
            size = reader.final_length()
            if size is None or size < layout.FOOTER:
                return False
            tail = reader.dup()
            tail.seek(reader.start() + size - layout.FOOTER)
            return probe(ProbeInput("", "", size, b"", tail.peek(layout.FOOTER))) is not None

        def make_root_node(
            self, parent: pparse.Node | None = None, init_state: type[TfTableState] = TfTableFooter,
        ) -> pparse.Node:
            return self.new_node(
                parent, reader=self.source().open(), state=init_state, value=dict(blocks=[], diagnostics=[]),
            )

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = "data.sst") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def claim(listing: Listing) -> Iterator[Claim]:
    """Group enumerated V2 shard siblings after checking typed index evidence."""
    from thirdparty.pparse.view.tf_table import TfTable

    for entry in listing.entries:
        match = entry.matches.get(MODULE)
        if entry.is_group or not entry.name.endswith(".index") or match is None or match.rank < Rank.STRUCTURE:
            continue
        prefix = entry.name.removesuffix(".index") + ".data-"
        siblings = {item.name: item.path for item in listing.entries if item.name.startswith(prefix)}
        if not siblings:
            continue
        try:
            raw = listing.read(entry.path, max_bytes=4 << 20)
        except (ValueError, OSError, pparse.EndOfDataException):
            continue
        table = TfTable().from_bytesio(io.BytesIO(raw), fname=entry.name)
        if not table.complete:
            continue
        checkpoint = table.checkpoint()
        if checkpoint.version != 2:
            continue
        members = {}
        for ordinal in range(checkpoint.provenance["shards"]):
            name = checkpoint.shard_name(ordinal)
            if name in siblings:
                members[name] = siblings[name]
        if members:
            yield Claim(MODULE, entry.path, members)


INFO = ParserInfo(
    MODULE, probe=probe, label="sorted-string table", partial_ok=True,
    default_load=LoadPolicy("depth", max_depth=2, max_nodes=100_000), claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(TfTableState)
