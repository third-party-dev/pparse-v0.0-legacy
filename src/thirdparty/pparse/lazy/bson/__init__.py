"""BSON 1.1 (docs/formats/FORMAT-bson.md).

Value layout:

- The root is a list of the top-level documents (dump files are concatenations).
- double, int32, int64, string, bool and null are plain values.
- A document is a node holding a dict, an array a node holding a list. A
  repeated key, or an array key that is not the next index, turns the value into
  a list of ``[key, value]`` lists (``ctx().pairs``).
- Binary of subtype 0 is plain bytes; any other subtype is a node holding
  ``{"subtype": int, "data": node}``.
- The other types are nodes whose ``ctx().kind`` names the type.
- A string or binary longer than ``defer_bytes`` is a node over its payload,
  left unloaded; ``.value`` reads it.

BSON.jl type tags are ordinary documents here.

Options:

- ``defer_bytes`` (default 64 KiB): longest payload read during the parse.
  0 defers every non-empty one.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.bson import meta
from thirdparty.pparse.lazy.bson.node import NodeContext as BsonContext
from thirdparty.pparse.lazy.bson.state import BsonParsingState, BsonParsingStream


@pparse.parser_factory("thirdparty.pparse.lazy.bson")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    defer_bytes_option = int(kwargs.get("defer_bytes", 64 * 1024))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = BsonContext
        defer_bytes = defer_bytes_option


        # RULE: Parser knows extensions
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(meta.EXTENSIONS)


        # RULE: Parser knows magic
        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            root = pparse.Node(
                self._source.open(), self, default_value=[], parent=parent, ctx_class=BsonContext
            )
            root.ctx()._next_state(BsonParsingStream)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "bson") -> None:
            super().__init__(source, id, BsonParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.bson") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def _head_is_plausible(sample: ProbeInput, size: int) -> bool:
    """Walk the top-level elements of the first document as far as ``sample.head`` goes."""
    buf = sample.head
    pos = 4
    while pos < min(size - 1, len(buf)):

        def get(offset: int, n: int, base: int = pos) -> bytes:
            return buf[base + offset : base + offset + n]

        try:
            element = meta.element(get, size - 1 - pos)
        except meta.Short:
            return len(buf) < (sample.size or 0)  # the head ends here, the file goes on
        except ValueError:
            return False
        pos += element.offset + element.length
    if pos < len(buf):
        return pos == size - 1 and buf[pos] == 0
    return len(buf) < (sample.size or 0)


def probe(sample: ProbeInput) -> Optional[Match]:
    """BSON has no magic: STRUCTURE needs a head walk, EXTENSION just the name.

    The walk alone is enough when the first document's size is the file size;
    a shorter first document (concatenated documents) needs a matching extension.
    """
    named = sample.suffix in meta.EXTENSIONS
    size = int.from_bytes(sample.head[:4], "little", signed=True)
    total = sample.size
    if total is not None and meta.MIN_DOCUMENT <= size <= total and (size == total or named):
        if _head_is_plausible(sample, size):
            # The terminator of a document longer than the head, where it is cheap to read.
            last = sample.read_at(size - 1, 1) if sample.read_at and size > len(sample.head) else b""
            if last in (b"", b"\x00"):
                if size == total:
                    from thirdparty.pparse.view.flux import probe_bson_head

                    if probe_bson_head(sample.head):
                        return Match(Rank.STRUCTURE, "BSON with a Flux.jl datatype tag", "Flux BSON",
                                     {"defer_bytes": 0})
                return Match(Rank.STRUCTURE, "document size and element headers", "BSON data")
    if named:
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "BSON data")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.bson",
    probe=probe,
    label="BSON data",
    default_load=LoadPolicy("depth", max_depth=16),
    expansion=120,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the BSON parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.bson", configure_pparser, INFO)
    registry.register_type(BsonContext)
    registry.register_type(BsonParsingState)
