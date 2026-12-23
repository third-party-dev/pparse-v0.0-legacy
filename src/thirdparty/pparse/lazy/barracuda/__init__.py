"""Unity Barracuda ``.nn`` models. See docs/formats/FORMAT-barracuda.md.

Value layout of the root (result key ``barracuda``; offsets are relative to the extraction start)::

    version, inputs: [{name, shape}], outputs: [str], memories: [{shape, input, output}],
    layers: [{name, type, activation, pads, strides, pool, axis, alpha, beta, inputs,
              tensors: [{name, shape, offset, itemsize, length}]}],
    weights_type (version >= 20), data_offset, data_length,
    data: [Node (UNLOADED)]        # one per tensor, in layer order
    trailer: {ir_source, ir_version, producer_name, warnings, metadata}   # when bytes follow the weights
    regions: [padding | opaque]
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import BarracudaState, Header

MODULE = "thirdparty.pparse.lazy.barracuda"
VERSIONS = range(16, 21)


def _plausible_header(head: bytes) -> bool:
    """version, then the first input record must be a sane name and shape."""
    try:
        version, count, length = struct.unpack_from("<qii", head)
        if version % 0xFF not in VERSIONS or not 0 < count <= 1024 or not 0 < length <= 1024:
            return False
        name = head[16 : 16 + length]
        rank = struct.unpack_from("<i", head, 16 + length)[0]
        return len(name) == length and name.isascii() and name.decode().isprintable() and 0 < rank <= 8
    except struct.error:
        return False


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:2048])
    named = sample.suffix == ".nn"
    if len(head) >= 16 and head[1:8] == bytes(7) and _plausible_header(head):
        version = head[0]
        return Match(Rank.STRUCTURE if named else Rank.MAGIC, f"Barracuda version {version} and input record", "Barracuda model")
    return Match(Rank.EXTENSION, "extension .nn", "Barracuda model") if named else None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "barracuda") -> None:
            super().__init__(source, id, BarracudaState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False  # no signature

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".nn")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="Barracuda model", default_load=LoadPolicy("lazy"), partial_ok=True),
    )
    registry.register_type(BarracudaState)
