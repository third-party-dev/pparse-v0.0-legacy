"""ncnn graphs: ``.param`` (text), ``.param.bin`` (binary) and PNNX ``.pnnx.param``. See docs/formats/FORMAT-ncnn.md.

Value layout of the root (result key ``ncnn``; offsets are relative to the extraction start)::

    encoding: "text" | "binary", dialect: "ncnn" | "pnnx", legacy: bool (no magic line, positional parameters),
    layer_count, blob_count,
    layers: [{index, type, type_index (binary), name, inputs: [blob], outputs: [blob], params: {id: value},
              offset, length}],
    regions: [opaque]                       # anything after the last layer

A binary graph stores no names: layers are named by position and blobs by index, and its parameter values are
the raw 32-bit words as signed integers (the file does not say which are floats; the view uses the layer table).
The weights file is a separate parser, ``lazy/ncnn/weights``.
"""

from __future__ import annotations

import re
import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ncnn import meta
from thirdparty.pparse.lazy.ncnn.state import NcnnState, Start
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.ncnn"
_MAGIC_BYTES = struct.pack("<I", meta.MAGIC)
_TEXT = re.compile(rb"\A7767517[ \t]*\r?\n[ \t]*(\d+)[ \t]+(\d+)[ \t]*\r?(?:\n|\Z)")
# The format before the magic existed: the counts, then an Input layer.
_LEGACY = re.compile(rb"\A(\d+)[ \t]+(\d+)[ \t]*\r?\nInput[ \t]+\S+[ \t]+0[ \t]+\d+[ \t]")
_GRAPH_NAMES = (".param", ".param.bin", ".cfg.ncnn", ".ncnnmodel")


def sniff(head: bytes) -> Optional[str]:
    """``text``, ``legacy`` or ``binary`` from the first bytes; ``None`` when they are not an ncnn graph."""
    if head[:4] == _MAGIC_BYTES and len(head) >= 12:
        layers, blobs = struct.unpack_from("<ii", head, 4)
        return "binary" if 0 < layers <= meta.MAX_COUNT and 0 < blobs <= meta.MAX_COUNT else None
    match = _TEXT.match(head)
    if match:
        return "text"
    return "legacy" if _LEGACY.match(head) else None


def probe(sample: ProbeInput) -> Optional[Match]:
    kind = sniff(bytes(sample.head[:4096]))
    if kind == "binary":
        return Match(Rank.STRUCTURE, "ncnn binary graph magic and counts", "ncnn graph")
    if kind == "text":
        pnnx = re.search(rb"\n(?:pnnx|nn|F|torch|Tensor)\.", sample.head[:4096])
        return Match(Rank.STRUCTURE, "ncnn text magic 7767517 and counts", "PNNX graph" if pnnx else "ncnn graph")
    if kind == "legacy" and sample.name.lower().endswith(_GRAPH_NAMES):
        return Match(Rank.STRUCTURE, "ncnn graph without a magic line", "ncnn graph")
    if sample.name.lower().endswith((".cfg.ncnn", ".ncnnmodel", ".ncnn.param")):
        return Match(Rank.EXTENSION, "ncnn graph name", "ncnn graph")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "ncnn") -> None:
            super().__init__(source, id, NcnnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return sniff(bytes(cursor.peek(4096))) in ("text", "binary")

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(_GRAPH_NAMES)

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

        @staticmethod
        def from_fpath(fpath: str, parent: Optional[Any] = None) -> pparse.Parser:
            """A parser over the file at ``fpath``; with ``parent`` the extraction is linked as its child."""
            data = pparse.FileData(path=fpath)
            provenance = None
            if parent is not None:
                source = parent if isinstance(parent, pparse.Extraction) else parent.ctx().parser().source()
                provenance = pparse.File(fpath, relative_to=source)
            reader = pparse.Range(data.open(), data.length)
            return Parser(pparse.BytesExtraction.for_reader(fpath, reader, parent=parent, provenance=provenance))

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label="ncnn graph", default_load=LoadPolicy("lazy"), partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(NcnnState)
