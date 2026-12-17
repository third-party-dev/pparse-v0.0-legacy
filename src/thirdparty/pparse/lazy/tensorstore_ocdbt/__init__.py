"""Identify and parse TensorStore OCDBT manifest, version and B+tree objects."""

from __future__ import annotations

import re
from typing import Any, Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tensorstore_ocdbt import layout
from thirdparty.pparse.lazy.tensorstore_ocdbt.container import OcdbtContainer
from thirdparty.pparse.lazy.tensorstore_ocdbt.state import OcdbtHeader, OcdbtState
from thirdparty.pparse.lib.crc32c import crc32c
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.tensorstore_ocdbt"
NUMBERED = re.compile(r"manifest\.([0-9a-f]{16})\Z")
MAX_DECODED = 16 << 20


def probe(sample: ProbeInput) -> Match | None:
    raw = sample.head[:4096]
    kind = layout.MAGIC.get(raw[:4])
    if kind is None:
        return None
    label = f"TensorStore OCDBT {kind}"
    try:
        obj = layout.header(raw[:layout.HEADER_MAX])
    except pparse.EndOfDataException:
        return Match(Rank.MAGIC, "OCDBT signature and incomplete header", label)
    except ValueError:
        return None
    size, version = obj["size"], obj["version"]
    label += f" v{version}"
    if sample.size is not None and (size > sample.size or (kind == "manifest" and size != sample.size)):
        return Match(Rank.MAGIC, "OCDBT signature and mismatched extent", label)
    if size <= len(raw):
        if crc32c(raw[:size - 4]) != int.from_bytes(raw[size - 4:size], "little"):
            return Match(Rank.MAGIC, "OCDBT signature with invalid CRC32C", label)
        return Match(Rank.STRUCTURE, "OCDBT envelope with verified CRC32C", label)
    return Match(Rank.MAGIC, "OCDBT signature and bounded length field", label)


@pparse.parser_factory(MODULE)
def configure_pparser(
    max_object_bytes: int = layout.MAX_OBJECT, max_decoded_bytes: int = MAX_DECODED, expected_kind: str = "",
) -> type[pparse.Parser]:
    if not 0 < max_object_bytes <= layout.MAX_OBJECT or not 0 < max_decoded_bytes <= layout.MAX_OBJECT:
        raise ValueError("invalid OCDBT object byte budget")

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tensorstore_ocdbt") -> None:
            super().__init__(source, id, OcdbtState)
            self.max_object_bytes = max_object_bytes
            self.max_decoded_bytes = max_decoded_bytes
            self.expected_kind = expected_kind

        @staticmethod
        def match_extension(fname: str) -> bool:
            name = fname.rsplit("/", 1)[-1]
            return name == "manifest.ocdbt" or NUMBERED.fullmatch(name) is not None

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(4) in layout.MAGIC

        def make_root_node(
            self, parent: pparse.Node | None = None, init_state: type[OcdbtState] = OcdbtHeader,
        ) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), state=init_state, value={})

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = "manifest.ocdbt") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def claim(listing: Listing) -> Iterator[Claim]:
    """Associate enumerated numbered manifests with their anchor."""
    anchor = listing.get("manifest.ocdbt")
    if anchor is None or anchor.is_group or MODULE not in anchor.matches:
        return
    siblings = {item.name: item.path for item in listing.entries if NUMBERED.fullmatch(item.name) and not item.is_group}
    if siblings:
        yield Claim(MODULE, anchor.path, siblings)


INFO = ParserInfo(
    MODULE, probe=probe, label="TensorStore OCDBT", partial_ok=True,
    default_load=LoadPolicy("depth", max_depth=1, max_nodes=100_000), claim=claim, container=OcdbtContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(OcdbtState)
