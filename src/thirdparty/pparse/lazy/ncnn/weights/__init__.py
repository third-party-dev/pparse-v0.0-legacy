"""ncnn weights (``.bin``): buffers without a table, laid out by the graph. See docs/formats/FORMAT-ncnn.md.

Value layout of the root (result key ``ncnn_weights``; offsets are relative to the extraction start)::

    graph: Node | None (the ``lazy/ncnn`` parse), graph_source: "member" | "option" | "sibling" | None,
    tensors: [{name: "<layer>.<buffer>", layer, type, shape, offset, nbytes, data: Node (UNLOADED),
               flag (buffers that store one), table_offset (256 float32, for U8 lookup indices)}],
    custom_layers: [layer index]            # types ncnn does not define, taken to have no weights
    unsupported: {layer, type, error}       # only when the layout stopped early
    regions: [padding | opaque | missing]
"""

from __future__ import annotations

import struct
from typing import Any, Iterator, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import MODULE as GRAPH_MODULE
from thirdparty.pparse.lazy.ncnn import meta
from thirdparty.pparse.lazy.ncnn.weights.state import FindGraph, NcnnWeightsState, graph_names
from thirdparty.pparse.lib.identify import Claim, Listing, LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.ncnn.weights"


def probe(sample: ProbeInput) -> Optional[Match]:
    """A flag word other than zero at offset 0, or a name only ncnn uses. A plain ``.bin`` needs its graph (``claim``)."""
    name = sample.name.lower()
    if name.endswith(".param.bin"):
        return None
    if name.endswith((".bin", ".ncnn")) and len(sample.head) >= 8:
        flag = struct.unpack_from("<I", sample.head)[0]
        if flag and flag in meta.FLAGS:
            return Match(Rank.MAGIC, f"ncnn weight flag {flag:#010x}", "ncnn weights")
    if name.endswith((".ncnn.bin", ".weights.ncnn")):
        return Match(Rank.EXTENSION, "ncnn weights name", "ncnn weights")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(param: Optional[str] = None, find_param: bool = True, **kwargs: Any) -> Type[pparse.Parser]:
    """``param``: path of the graph; ``find_param``: look for it beside a file-backed weights file."""

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "ncnn_weights") -> None:
            super().__init__(source, id, NcnnWeightsState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            head = bytes(cursor.peek(4))
            return len(head) == 4 and any(head) and struct.unpack("<I", head)[0] in meta.FLAGS

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and bool(graph_names(fname))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=FindGraph)

    return Parser


def claim(listing: Listing) -> Iterator[Claim]:
    """The weights file with the graph of the same stem. PNNX weights are a zip archive and stay with that parser."""
    by_path = {entry.path: entry for entry in listing.entries if not entry.is_group}
    for path in by_path:
        for name in graph_names(path):
            graph = by_path.get(name)
            match = graph.matches.get(GRAPH_MODULE) if graph is not None else None
            if match is not None and match.rank >= Rank.STRUCTURE and match.label != "PNNX graph":
                yield Claim(MODULE, path, {"param": name}, frozenset({"param"}), Rank.STRUCTURE)
                break


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label="ncnn weights", default_load=LoadPolicy("lazy"), partial_ok=True, claim=claim)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(NcnnWeightsState)
