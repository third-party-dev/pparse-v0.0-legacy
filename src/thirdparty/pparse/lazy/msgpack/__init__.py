"""MessagePack container (docs/formats/FORMAT-msgpack.md).

Value layout:

- The root is a list of the top-level objects (normally one).
- nil, bool, int, float, str and bin are plain values.
- An array is a node holding a list, a map a node holding a dict. A map with a
  key that cannot be a dict key (array, map, ext, invalid UTF-8) or that equals
  an earlier one holds a list of ``[key, value]`` lists (``ctx().pairs``).
- An ext is a node holding ``{"ext_type": int, "data": node}``; the data node's
  value is the payload bytes.
- A str that is not valid UTF-8 is a node over its payload with a bytes value.
- A str or bin longer than ``defer_bytes`` is a node over its payload, left
  unloaded; ``.value`` reads it. So is the data node of a larger ext.

Options:

- ``defer_bytes`` (default 64 KiB): longest payload read during the parse.
  0 defers every non-empty one.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.msgpack import meta
from thirdparty.pparse.lazy.msgpack.node import NodeContext as MsgpackContext
from thirdparty.pparse.lazy.msgpack.state import MsgpackParsingState, MsgpackParsingStream


@pparse.parser_factory("thirdparty.pparse.lazy.msgpack")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    defer_bytes_option = int(kwargs.get("defer_bytes", 64 * 1024))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = MsgpackContext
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
                self._source.open(), self, default_value=[], parent=parent, ctx_class=MsgpackContext
            )
            root.ctx()._next_state(MsgpackParsingStream)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "msgpack") -> None:
            super().__init__(source, id, MsgpackParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.msgpack") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def _walk_head(sample: ProbeInput) -> Optional[str]:
    """Walk the element headers of the first object in ``sample.head``, building no values.

    Returns:
        ``None`` if the head holds a 0xc1 type byte (not MessagePack).
        ``"whole"``: the first object ends exactly at the end of the file.
        ``"head"``: the head ends inside the first object and the file goes on.
        ``"no"``: anything else; not evidence for MessagePack, but not proof against it.
    """
    buf, size = sample.head, sample.size
    pos, pending = 0, 1
    plausible = True
    while pending:
        try:
            head = meta.header(buf, pos)
        except ValueError:
            return None
        if head is None:
            break
        if pos == 0 and (head.kind not in ("array", "map") or not head.children):
            plausible = False  # keep walking: a later 0xc1 still rules the data out
        end = pos + head.header_len + head.body_len
        if size is not None and end > size:
            return "no"
        if end > len(buf):
            break
        if head.kind == "str":
            try:
                buf[pos + head.header_len : end].decode("utf-8")
            except UnicodeDecodeError:
                plausible = False
        pos = end
        pending += head.children - 1
    if not plausible:
        return "no"
    if not pending:
        return "whole" if pos == size else "no"
    return "head" if size is None or size > len(buf) else "no"


def probe(sample: ProbeInput) -> Optional[Match]:
    """MessagePack has no magic: STRUCTURE needs a head walk, EXTENSION just the name.

    The walk alone is enough when it consumes the whole file; one that only
    covers the head needs a matching extension.
    """
    walk = _walk_head(sample)
    if walk is None:
        return None
    named = sample.suffix in meta.EXTENSIONS
    if walk == "whole":
        return Match(Rank.STRUCTURE, "one array or map spans the file", "MessagePack data")
    if walk == "head" and named:
        return Match(Rank.STRUCTURE, f"extension {sample.suffix} and element headers", "MessagePack data")
    if named:
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "MessagePack data")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.msgpack",
    probe=probe,
    label="MessagePack data",
    default_load=LoadPolicy("depth", max_depth=16),
    expansion=120,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the MessagePack parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.msgpack", configure_pparser, INFO)
    registry.register_type(MsgpackContext)
    registry.register_type(MsgpackParsingState)
