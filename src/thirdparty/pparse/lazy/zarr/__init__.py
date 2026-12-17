"""Zarr v2/v3 metadata identification and progressive JSON states."""

from __future__ import annotations

import json
from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr import metadata
from thirdparty.pparse.lazy.zarr.container import ZarrContainer
from thirdparty.pparse.lazy.zarr.state import ZarrStart, ZarrState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.zarr"
PROBE_BYTES = 4096


def probe(sample: ProbeInput) -> Match | None:
    name = metadata.basename(sample.name)
    if name not in metadata.NAMES:
        return None
    head = sample.head[:PROBE_BYTES]
    if not head.lstrip().startswith(b"{"):
        return Match(Rank.EXTENSION, "Zarr metadata basename", "Zarr") if not head.strip() else None
    incomplete = sample.size is None or sample.size > len(head)
    try:
        document = json.loads(head)
    except (ValueError, RecursionError):
        return Match(Rank.EXTENSION, "Zarr metadata basename and incomplete JSON", "Zarr") if incomplete else None
    info = metadata.classify(name, document)
    if info is None:
        return None
    version, kind = info
    return Match(Rank.STRUCTURE, f"Zarr v{version} {kind} metadata", f"Zarr v{version} {kind}")


@pparse.parser_factory(MODULE)
def configure_pparser(metadata_name: str = "", max_metadata_bytes: int = metadata.MAX_METADATA) -> type[pparse.Parser]:
    if metadata_name and metadata_name not in metadata.NAMES + metadata.AUXILIARY:
        raise ValueError("unknown Zarr metadata basename")
    if not 0 < max_metadata_bytes <= metadata.MAX_METADATA:
        raise ValueError("invalid Zarr metadata byte limit")

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "zarr") -> None:
            super().__init__(source, id, ZarrState)
            self.metadata_name = metadata_name or metadata.basename(source.name())
            self.max_metadata_bytes = max_metadata_bytes

        @staticmethod
        def match_extension(fname: str) -> bool:
            return metadata.basename(fname) in metadata.NAMES

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        def make_root_node(self, parent: pparse.Node | None = None, init_state: type[ZarrState] = ZarrStart) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=init_state, value={})

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = ".zarray") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


INFO = ParserInfo(
    MODULE, probe=probe, label="Zarr", partial_ok=True,
    default_load=LoadPolicy("depth", max_depth=32, max_nodes=100_000), container=ZarrContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(ZarrState)
