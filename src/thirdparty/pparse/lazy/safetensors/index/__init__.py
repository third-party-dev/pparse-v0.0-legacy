"""Safetensors checkpoint index identification and scanner claims."""

from __future__ import annotations

import re
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import PROBE_HEAD, Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.safetensors import probe as probe_shard
from thirdparty.pparse.lazy.safetensors.index.state import SafetensorsIndexParsingIndex, SafetensorsIndexParsingState
from thirdparty.pparse.lazy.safetensors.meta import MAX_HEADER_SIZE, MAX_INDEX_SIZE, index_weight_map, parse_object

MODULE = "thirdparty.pparse.lazy.safetensors.index"
INDEX_NAME = re.compile(r".+\.safetensors\.index(?:\.[^.]+)*\.json", re.IGNORECASE)


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname and INDEX_NAME.fullmatch(fname))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            length = cursor.data().length
            size = None if length is None else length - cursor.tell()
            return _matches_structure(cursor.peek(PROBE_HEAD), size)

        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[SafetensorsIndexParsingState] = SafetensorsIndexParsingIndex,
        ) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=init_state)

        def __init__(self, source: pparse.Extraction, id: str = "safetensors_index") -> None:
            super().__init__(source, id, SafetensorsIndexParsingState)

    return Parser


def _matches_structure(head: bytes, size: Optional[int]) -> bool:
    if size is not None and size > len(head):
        return False
    try:
        index_weight_map(parse_object(head))
    except ValueError:
        return False
    return True


def probe(sample: ProbeInput) -> Optional[Match]:
    if sample.first_byte() == b"{" and _matches_structure(sample.head, sample.size):
        return Match(Rank.STRUCTURE, "JSON weight_map of Safetensors shards", "safetensors index")
    if INDEX_NAME.fullmatch(sample.name):
        return Match(Rank.EXTENSION, "Safetensors index filename", "safetensors index")
    return None


def claim(listing: Listing) -> Iterator[Claim]:
    """Claim complete sibling sets after checking the full index within the read budget."""
    for entry in listing.entries:
        if entry.is_group or MODULE not in entry.matches:
            continue
        try:
            raw = listing.read(entry.path, MAX_INDEX_SIZE)
            if entry.size is not None and len(raw) != entry.size:
                continue
            mapping = index_weight_map(parse_object(raw))
        except (ValueError, OSError):
            continue

        members = {}
        for shard in dict.fromkeys(mapping.values()):
            found = listing.get(shard)
            if found is None or found.is_group or found.name != shard:
                break
            sample = listing.sample(found.path)
            if sample is not None:
                match = probe_shard(sample)
                header_length = int.from_bytes(sample.head[:8], "little")
                pending_header = (
                    len(sample.head) >= 8
                    and 2 <= header_length <= MAX_HEADER_SIZE
                    and len(sample.head) < 8 + header_length
                    and (sample.size is None or 8 + header_length <= sample.size)
                )
                prefix = sample.head[8:].lstrip(b" \t\r\n")
                if pending_header and prefix and not prefix.startswith(b"{"):
                    break
                if not pending_header and (match is None or match.rank != Rank.STRUCTURE):
                    break
            members[shard] = found.path
        else:
            yield Claim(MODULE, entry.path, members, frozenset(members))


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="safetensors index",
    default_load=LoadPolicy("full"),
    partial_ok=True,
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(SafetensorsIndexParsingState)
