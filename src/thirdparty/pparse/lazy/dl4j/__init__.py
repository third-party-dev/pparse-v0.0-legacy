"""Deeplearning4j model zips (``ModelSerializer``): ``configuration.json`` + ND4J ``coefficients.bin`` (+ ``updaterState.bin``).

Value layout of the root (result key ``dl4j``; array offsets are relative to the decompressed member)::

    zip: Node (the zip parse), members: {name: {length, compressed, method}},
    config: {kind, keys, layers: [{index, name, vertex, class, params}], inputs, outputs, order_source, nbytes, error?},
    arrays: {member: {alloc, shape_type, shape_info, rank, shape, stride, order, extras, data_alloc, count, type, dtype,
                      elem_size, data_offset, nbytes, available, complete, member_length, error?}},
    tensors: {name: Node (UNLOADED big-endian bytes)},
    tensor_info: {name: {layer, param, shape, elem_count, order, type, offset, nbytes, order_evidence, data?}},
    regions, diagnostics, metadata

See docs/formats/FORMAT-dl4j.md.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.dl4j import meta
from thirdparty.pparse.lazy.dl4j.state import Dl4jBlobContext, Dl4jParsingState, Dl4jParsingZip
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.dl4j"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        @staticmethod
        def match_extension(fname: str) -> bool:
            return False   # .zip/.json/.bin are too generic; identification goes through the member names

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[Dl4jParsingState] = Dl4jParsingZip
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root

        def __init__(self, source: pparse.Extraction, id: str = "dl4j") -> None:
            super().__init__(source, id, Dl4jParsingState)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """A zip listing both ``configuration.json`` and ``coefficients.bin`` (STRUCTURE)."""
    from thirdparty.pparse.lazy.zip.container import central_directory_names, local_header_names

    names = central_directory_names(sample)
    if names is None and sample.head[:4] == b"PK\x03\x04":
        names = local_header_names(sample.head) or None
    if names and meta.MEMBER_CONFIG in names and meta.MEMBER_COEFFICIENTS in names:
        extra = " + updaterState.bin" if meta.MEMBER_UPDATER in names else ""
        return Match(Rank.STRUCTURE, f"zip with configuration.json + coefficients.bin{extra}", "DL4J model zip")
    return None


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="DL4J model zip",
    supersedes=("thirdparty.pparse.lazy.zip",),
    default_load=LoadPolicy("full"),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(Dl4jParsingState)
    registry.register_type(Dl4jBlobContext)
