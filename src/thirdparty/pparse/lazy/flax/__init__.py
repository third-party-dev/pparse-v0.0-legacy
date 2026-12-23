"""Flax msgpack state dicts, their sharded index and Orbax PyTree metadata. See docs/formats/FORMAT-flax.md.

Value layout of the root (result key ``flax``), by ``kind``::

    state:  {kind, msgpack: Node (lazy/msgpack), regions}
    json:   {kind, json: Node, regions}     # flax_model.msgpack.index.json, or an Orbax checkpoint's _METADATA

Orbax arrays are in a TensorStore OCDBT/Zarr store beside ``_METADATA``; the view opens it with ``view/zarr``.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import Claim, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import FlaxState, Start

MODULE = "thirdparty.pparse.lazy.flax"
# An ext of type 1 (fixext or ext 8/16/32) holding (shape, dtype name, ...).
_NDARRAY = re.compile(
    rb"(?:[\xd4-\xd8]|\xc7.|\xc8..|\xc9....)\x01\x93(?:[\x90-\x9f]|\xdc..)[\x00-\xff]{0,72}?"
    rb"(?:float|bfloat|int|uint|bool|complex)",
    re.DOTALL,
)
_SHARD = re.compile(r"-\d+-of-\d+\.msgpack$")


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    name = sample.name.lower()
    if head.lstrip()[:1] == b"{":
        if b'"tree_metadata"' in head and b'"key_metadata"' in head:
            return Match(Rank.STRUCTURE, "Orbax PyTree metadata keys", "Orbax checkpoint metadata")
        if b'"weight_map"' in head and b".msgpack" in head:
            return Match(Rank.STRUCTURE, "weight_map of msgpack shards", "Flax shard index")
        return None
    if not head or not (0x80 <= head[0] <= 0x8F or head[0] in (0xDE, 0xDF)):
        return None
    if _NDARRAY.search(head[: 64 * 1024]):
        return Match(Rank.STRUCTURE, "msgpack map with an ndarray ext", "Flax state dict")
    if name.endswith(".msgpack") and name.startswith("flax_model"):
        return Match(Rank.MAGIC, "msgpack map named flax_model", "Flax state dict")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "flax") -> None:
            super().__init__(source, id, FlaxState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False  # no signature

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".msgpack")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def claim(listing: Any) -> Iterator[Claim]:
    """``<base>.msgpack.index.json`` with ``<base>-NNNNN-of-MMMMM.msgpack`` beside it."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path, anchor in by_path.items():
        if not path.lower().endswith(".msgpack.index.json") or anchor.matches.get(MODULE) is None:
            continue
        base = path[: -len(".msgpack.index.json")]
        members = {
            other.rsplit("/", 1)[-1]: other
            for other in by_path
            if other.startswith(base + "-") and _SHARD.match(other[len(base) :])
        }
        if members:
            yield Claim(MODULE, path, members, rank=Rank.STRUCTURE)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Flax",
            supersedes=("thirdparty.pparse.lazy.msgpack", "thirdparty.pparse.lazy.json"),
            default_load=LoadPolicy("depth", max_depth=64),
            claim=claim,
        ),
    )
    registry.register_type(FlaxState)
