"""Tengine ``.tmfile`` (tm2) models. See docs/formats/FORMAT-tengine.md.

Value layout of the root (result key ``tengine``)::

    version, source_format, sub_format, root_offset, model_name, subgraph_offsets
    subgraphs: [{id, name, graph_layout, model_layout, inputs, outputs, sub_info_count,
                 nodes: [...], tensors: [...], buffers: [{offset, size}]}]
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import Header, TengineState

MODULE = "thirdparty.pparse.lazy.tengine"


def _root_is_sound(sample: ProbeInput, root: int) -> bool:
    """The root table names a known source format and a short in-file subgraph vector."""
    read = sample.read_at
    if read is None:
        if root + 16 > len(sample.head):
            return False
        read = lambda offset, length: bytes(sample.head[offset : offset + length])
    data = bytes(read(root, 16))
    if len(data) < 16:
        return False
    source, _, subgraphs, _ = struct.unpack("<4I", data)
    count = bytes(read(subgraphs, 4)) if source < 32 and 12 <= subgraphs < (sample.size or 1 << 62) else b""
    return len(count) == 4 and 0 < int.from_bytes(count, "little") <= 64


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:12])
    if len(head) < 12 or head[:2] != b"\x02\x00" or head[6:8] != b"\0\0":
        return None
    minor, compiled = struct.unpack_from("<2H", head, 2)
    root = int.from_bytes(head[8:12], "little")
    if minor > 15 or compiled > 15 or root < 12 or (sample.size is not None and root + 16 > sample.size):
        return None
    reason = f"tm2 header v2.{minor}"
    if _root_is_sound(sample, root):
        return Match(Rank.STRUCTURE, reason + " and root table", "Tengine tm2 model")
    if sample.suffix == ".tmfile":
        return Match(Rank.EXTENSION, reason, "Tengine tm2 model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tengine") -> None:
            super().__init__(source, id, TengineState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False  # no magic

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".tmfile")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="Tengine tm2 model", default_load=LoadPolicy("lazy"), partial_ok=True),
    )
    registry.register_type(TengineState)
