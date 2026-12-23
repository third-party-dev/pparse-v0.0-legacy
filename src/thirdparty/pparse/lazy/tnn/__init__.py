"""Tencent TNN: ``.tnnproto`` (a text graph, not protobuf) and ``.tnnmodel`` (weights). See docs/formats/FORMAT-tnn.md.

Value layout of the root (result key ``tnn``; offsets are relative to the extraction start)::

    kind: "graph", version: 0 | 1 | 2 (0: no magic),
    blob_count, inputs: [{name, shape, type}], blobs: [name], outputs: [name], layer_count,
    layers: [{index, type, name, inputs, outputs, params: [word], offset, length}]

    kind: "weights", version, resource_count,
    resources: [{index, type_id, type, name, fields: {}, buffers: [buffer], offset, length}],
    constants: [buffer]                     # the optional map of named constants
    unsupported: reason                     # only when the layout stopped early
    regions: [opaque]

    buffer: {name, type, shape (None in version 1), elem_count, nbytes, offset, data: Node (UNLOADED)}

The weights carry their own layer types and names, so each file parses alone; the view joins them.
"""

from __future__ import annotations

import re
import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tnn import meta
from thirdparty.pparse.lazy.tnn.state import Start, TnnState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.tnn"
_TEXT = re.compile(rb'\A"1 \d+ 1 (4206624770|4206624772) *,"\r?\n')
_OLD_TEXT = re.compile(rb'\A"1 \d+ 1 *,"\r?\n"')


def resource_at(head: bytes, at: int) -> bool:
    """Whether a resource of a known layer type starts at ``at``."""
    if len(head) < at + 8:
        return False
    size = struct.unpack_from("<i", head, at + 4)[0]
    return 0 < size <= 64 and head[at + 8 : at + 8 + size].decode("latin-1") in meta.TYPE_NAMES


def sniff(head: bytes) -> Optional[str]:
    """``text``, ``old text``, ``model``, ``magic`` (a model that cannot be checked further) or ``old model``."""
    if head[:1] == b'"':
        return "text" if _TEXT.match(head) else "old text" if _OLD_TEXT.match(head) else None
    if len(head) >= 8 and struct.unpack_from("<I", head)[0] in meta.VERSIONS:
        if resource_at(head, 8):
            return "model"
        return "magic" if struct.unpack_from("<I", head, 4)[0] & 0x1FFFFFFF < meta.MAX_LAYERS else None
    if len(head) >= 4 and 0 < struct.unpack_from("<I", head)[0] < meta.MAX_LAYERS and resource_at(head, 4):
        return "old model"
    return None


def probe(sample: ProbeInput) -> Optional[Match]:
    kind = sniff(bytes(sample.head[:4096]))
    name = sample.name.lower()
    if kind == "text":
        version = 1 if b"4206624770" in sample.head[:64] else 2
        return Match(Rank.STRUCTURE, f"TNN graph header, version {version}", "TNN graph")
    if kind in ("model", "magic"):
        version = meta.VERSIONS[struct.unpack_from("<I", sample.head)[0]]
        rank = Rank.STRUCTURE if kind == "model" else Rank.MAGIC
        return Match(rank, f"TNN model magic, version {version}", "TNN weights")
    if kind == "old model":
        return Match(Rank.STRUCTURE, "resource count and a TNN layer type, no magic", "TNN weights")
    if kind == "old text" and name.endswith(".tnnproto"):
        return Match(Rank.MAGIC, "TNN graph header without a magic", "TNN graph")
    if name.endswith((".tnnproto", ".tnnmodel")):
        return Match(Rank.EXTENSION, "TNN file name", "TNN graph" if name.endswith("proto") else "TNN weights")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tnn") -> None:
            super().__init__(source, id, TnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return sniff(bytes(cursor.peek(4096))) in ("text", "model", "magic", "old model")

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".tnnproto", ".tnnmodel"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label="TNN model", default_load=LoadPolicy("lazy"), partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(TnnState)
