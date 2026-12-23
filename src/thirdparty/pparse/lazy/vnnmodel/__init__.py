"""JOYY VNN models (``.vnnmodel``): networks with inline half-precision weights, then the kernels chosen for each device.

Value of the root (result key ``vnnmodel``; offsets count from the file's start)::

    module, versions: [u32, u32], network_names, header_length, kernel_offset, end,
    networks: [{name, outputs, version, id, part, input_size: [h, w], macs, created: [y, m, d, h, m, s], device, description,
                layer_names, codes, offset, header_length,
                layers: [{index, type, code, name, inputs, uses, attributes, offset, length,
                          tensors: {weight | bias | slope: {shape, offset, nbytes, data: Node (UNLOADED)}}}]}],
    targets: [{network, slot, name, layer_count, kernels: [{kernel, quant, before, after, summary}]}]

Not related to VNN-LIB, the verification benchmarks. See docs/formats/FORMAT-vnnmodel.md.
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.vnnmodel import meta
from thirdparty.pparse.lazy.vnnmodel.state import Header, VnnState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.vnnmodel"
_TAG = struct.pack("<Q", 14) + b"VNModelInfoArr"


def _structure(head: bytes) -> bool:
    if head[:4] != meta.MAGIC or len(head) < 12:
        return False
    at = 12 + struct.unpack_from("<Q", head, 4)[0] + 8  # the module name and two numbers
    return at < 4096 and head[at : at + len(_TAG)] == _TAG


def probe(sample: ProbeInput) -> Optional[Match]:
    """The magic alone is weak; the first type name has to follow the module name."""
    if _structure(sample.head):
        return Match(Rank.STRUCTURE, "VNN magic and a VNModelInfoArr record", "JOYY VNN model")
    if sample.suffix == ".vnnmodel":
        return Match(Rank.EXTENSION, "extension .vnnmodel", "JOYY VNN model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "vnnmodel") -> None:
            super().__init__(source, id, VnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _structure(bytes(cursor.peek(4096)))

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".vnnmodel")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label="JOYY VNN model", default_load=LoadPolicy("lazy"), partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(VnnState)
