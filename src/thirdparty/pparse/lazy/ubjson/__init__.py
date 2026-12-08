"""UBJSON Draft 12 (docs/formats/FORMAT-ubjson.md).

Value layout:

- The root is a list of the top-level values (normally one).
- Null, bool, integers, floats, char and string are plain values.
- An array is a node holding a list, an object a node holding a dict. An object
  with a repeated key holds a list of ``[key, value]`` lists (``ctx().pairs``).
- An array typed with a fixed-width number or char is one node (``typed``) whose
  value is the packed big-endian bytes; ``ctx().dtype`` and ``count`` say what
  they are.
- An array typed Z, T, F or N is one node (``repeat``) with value ``None``; it
  is never expanded.
- A high-precision number is a node (``H``) holding its digits as text.
- A payload longer than ``defer_bytes`` is left unloaded; ``.value`` reads it.

Options:

- ``defer_bytes`` (default 64 KiB): longest payload read during the parse.
  0 defers every non-empty one.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.ubjson import meta
from thirdparty.pparse.lazy.ubjson.node import NodeContext as UbjsonContext
from thirdparty.pparse.lazy.ubjson.state import UbjsonParsingState, UbjsonParsingStream


@pparse.parser_factory("thirdparty.pparse.lazy.ubjson")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    defer_bytes_option = int(kwargs.get("defer_bytes", 64 * 1024))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = UbjsonContext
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
                self._source.open(), self, default_value=[], parent=parent, ctx_class=UbjsonContext
            )
            root.ctx()._next_state(UbjsonParsingStream)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "ubjson") -> None:
            super().__init__(source, id, UbjsonParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.ubj") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def _walk_head(sample: ProbeInput) -> str:
    """Walk the first value in ``sample.head``, building nothing.

    Returns:
        ``"whole"``: it ends exactly at the end of the file. ``"head"``: the head
        ends inside it and the file goes on. ``"no"``: anything else.
    """
    buf, size = sample.head, sample.size
    if buf[:1] not in (b"[", b"{"):
        return "no"

    def get(offset: int, n: int) -> bytes:
        return buf[offset : offset + n]

    # Open containers: [name, $ type, elements left or -1].
    stack: list = []
    pos = 0
    try:
        while True:
            name, dtype, left = stack[-1] if stack else ("", "", -1)
            if stack:
                if left == 0:
                    stack.pop()
                    if not stack:
                        break
                    continue
                if not dtype:
                    first = meta.marker(get, pos)
                    if first == "N" or (left < 0 and first == ("]" if name == "array" else "}")):
                        pos += 1
                        if first != "N":
                            stack[-1][2] = 0
                        continue
                if name == "object":
                    length, begin = meta.integer(get, pos)
                    pos = begin + length
                    buf[begin:pos].decode("utf-8")
                if left > 0:
                    stack[-1][2] -= 1
            kind = dtype
            if not kind:
                kind = meta.marker(get, pos)
                pos += 1
            item = meta.item(get, kind, pos)
            pos = item.offset + item.length
            if item.kind in ("array", "object"):
                stack.append([item.kind, item.dtype, item.count])
            elif not stack:
                break
    except meta.Short as e:
        return "head" if size is None or (size > len(buf) and e.needed <= size) else "no"
    except ValueError:
        return "no"
    return "whole" if pos == size else "no"


def probe(sample: ProbeInput) -> Optional[Match]:
    """UBJSON has no magic: STRUCTURE needs a head walk, EXTENSION just the name.

    The walk alone is enough when it consumes the whole file; one that only
    covers the head needs a matching extension. Data made of brackets only is
    left to the JSON parser.
    """
    named = sample.suffix in meta.EXTENSIONS
    walk = _walk_head(sample)
    if sample.head.strip(b"[]{}"):
        if walk == "whole":
            return Match(Rank.STRUCTURE, "one array or object spans the file", "UBJSON data")
        if walk == "head" and named:
            return Match(Rank.STRUCTURE, f"extension {sample.suffix} and markers", "UBJSON data")
    if named:
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "UBJSON data")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.ubjson",
    probe=probe,
    label="UBJSON data",
    default_load=LoadPolicy("depth", max_depth=16),
    expansion=120,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the UBJSON parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.ubjson", configure_pparser, INFO)
    registry.register_type(UbjsonContext)
    registry.register_type(UbjsonParsingState)
