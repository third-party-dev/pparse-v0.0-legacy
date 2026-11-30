from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lib.identify import Claim, Listing
from typing import Iterator
from thirdparty.pparse.lazy.safetensors.index.state import SafetensorsIndexParsingIndex, SafetensorsIndexParsingState


@pparse.parser_factory("thirdparty.pparse.lazy.safetensors.index")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".json"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[SafetensorsIndexParsingState] = SafetensorsIndexParsingIndex,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "safetensors_index") -> None:
            super().__init__(source, id, SafetensorsIndexParsingState)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """safetensors index: a JSON object with a ``weight_map`` (STRUCTURE)."""
    if sample.first_byte() == b"{" and b'"weight_map"' in sample.head:
        return Match(Rank.STRUCTURE, "JSON with weight_map", "safetensors index")
    if sample.name.endswith(".safetensors.index.json"):
        return Match(Rank.EXTENSION, "name *.safetensors.index.json", "safetensors index")
    return None


def claim(listing: Listing) -> Iterator[Claim]:
    """Claim the shards listed in an index's ``weight_map`` (all required)."""
    import json

    for entry in listing.entries:
        match = entry.matches.get("thirdparty.pparse.lazy.safetensors.index")
        if entry.is_group or match is None or match.rank < Rank.STRUCTURE:
            continue
        try:
            index = json.loads(listing.read(entry.path))
            shards = sorted(set(index["weight_map"].values()))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        members = {}
        for shard in shards:
            found = listing.get(shard)
            if found is None:
                break
            members[shard] = found.path
        else:
            yield Claim("thirdparty.pparse.lazy.safetensors.index", entry.path, members, frozenset(members))


INFO = ParserInfo(
    "thirdparty.pparse.lazy.safetensors.index",
    probe=probe,
    label="safetensors index",
    default_load=LoadPolicy("full"),
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the safetensors index parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.safetensors.index", configure_pparser, INFO)
    registry.register_type(SafetensorsIndexParsingState)
