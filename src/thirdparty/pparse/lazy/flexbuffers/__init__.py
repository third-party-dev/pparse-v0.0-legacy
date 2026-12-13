"""FlexBuffers container (docs/formats/FORMAT-flexbuffers.md).

The root is at the end of the data and every child lies before its parent, so the
parse seeks backwards and reads only what it is asked for.

Value layout:

- The root is ``{"root_width": int, "root_type": packed byte, "value": value}``.
- null, bool, int, float, indirect scalars and keys are plain values; so are
  strings (``str``) and blobs (``bytes``) up to ``defer_bytes``.
- A longer string or blob, and a string or key that is not UTF-8, is a node over
  its payload. A longer one is left unloaded; ``.value`` reads it.
- A vector (or vector of keys) is a node holding a list, a map a node holding a
  dict, or a list of ``[key, value]`` lists when a key repeats or is not text.
  ``ctx().key_ref_info`` holds a node for each key.
- A typed vector is a node holding a list of numbers.
- A reference that breaks a rule is a node with the value
  ``{"invalid": reason, "ftype": .., "byte_width": .., "slot": bytes}``.
- A value that several parents share appears under each of them.

Options:

- ``defer_bytes`` (default 64 KiB): longest payload read during the parse.
- ``max_nodes`` (default 1,000,000): most nodes made (and 16 times as many
  container elements), also capped at 64 per byte of data.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.flexbuffers import meta
from thirdparty.pparse.lazy.flexbuffers.node import NodeContext as FlexbuffersContext
from thirdparty.pparse.lazy.flexbuffers.state import FlexbuffersParsingRoot, FlexbuffersParsingState


@pparse.parser_factory("thirdparty.pparse.lazy.flexbuffers")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    defer_bytes_option = int(kwargs.get("defer_bytes", 64 * 1024))
    max_nodes_option = int(kwargs.get("max_nodes", 1_000_000))

    class Parser(pparse.Parser):
        CONTEXT_CLASS = FlexbuffersContext
        defer_bytes = defer_bytes_option
        max_nodes = max_nodes_option


        # There is no extension and no magic.
        @staticmethod
        def match_extension(fname: str) -> bool:
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            root = pparse.Node(
                self._source.open(), self, default_value={}, parent=parent, ctx_class=FlexbuffersContext
            )
            root.ctx()._next_state(FlexbuffersParsingRoot)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "flexbuffers") -> None:
            super().__init__(source, id, FlexbuffersParsingState)
            # What is left of the limits (see state._budget).
            self._budget = None


        @staticmethod
        def from_reader(
            reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.flexbuffers"
        ) -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


# ----- probe -----

_PROBE_REFS = 64
_PROBE_READ = 4096
_PROBE_KEY = 256


def _window(sample: ProbeInput) -> Callable[[int, int], Optional[bytes]]:
    """``get(offset, length)`` over the sample, with a small ``read_at`` allowance; ``None``: not seen."""
    size = sample.size
    tail_at = size - len(sample.tail)
    budget = [_PROBE_READ]

    def get(offset: int, length: int) -> Optional[bytes]:
        end = offset + length
        if end <= len(sample.head):
            return sample.head[offset:end]
        if sample.tail and offset >= tail_at:
            return sample.tail[offset - tail_at : end - tail_at]
        if sample.read_at is not None and length <= budget[0]:
            budget[0] -= length
            data = sample.read_at(offset, length)
            return data if len(data) == length else None
        return None

    return get


def _walk(sample: ProbeInput) -> bool:
    """Whether the tail is a map or vector root and no rule is broken within the budget."""
    size = sample.size
    if size is None or size < 3:
        return False
    get = _window(sample)
    found = meta.root(get(size - 2, 2) or b"", size)
    if found is None:
        return False
    width, kind_byte, slot_at = found
    if meta.packed(kind_byte)[0] not in (meta.MAP, meta.VECTOR):
        return False

    refs = 0
    root_seen = False
    # (slot offset, slot width, packed type, target of the holding container)
    work = [(slot_at, width, kind_byte, slot_at + 1)]
    while work and refs < _PROBE_REFS:
        slot_at, slot_width, kind_byte, limit = work.pop()
        refs += 1
        ftype, width = meta.packed(kind_byte)
        if ftype not in meta.NAMES:
            return False
        slot = get(slot_at, slot_width)
        if ftype in meta.INLINE:
            if not meta.float_ok(ftype, slot_width):
                return False
            continue
        if slot is None:
            continue
        value = meta.uint(slot)
        target = slot_at - value
        prefix = meta.prefix_len(ftype, width)
        if target >= limit or target < prefix:
            return False

        if ftype == meta.KEY:
            data = get(target, min(_PROBE_KEY, size - target))
            if data is not None:
                end = data.find(0)
                if end < 0 and len(data) < _PROBE_KEY:
                    return False
            continue
        typed = meta.typed_vector(ftype)
        element = meta.INDIRECT.get(ftype, typed[0] if typed else None)
        if element is not None and not meta.float_ok(element, width):
            return False
        if ftype in meta.INDIRECT or (typed and typed[1] is not None):
            if target + width * (typed[1] if typed else 1) > size:
                return False
            continue

        head = get(target - prefix, prefix)
        if head is None:
            continue
        count = meta.uint(head[-width:])
        container = ftype in (meta.MAP, meta.VECTOR)
        extent = count * width + (count if container else 0) + (ftype == meta.STRING)
        if target + extent > size:
            return False
        if ftype == meta.STRING:
            if get(target + count, 1) not in (None, b"\0"):
                return False
            continue
        if not container and ftype not in meta.KEY_VECTORS:
            continue

        if not root_seen:
            # The root container is written last: only alignment may separate it from the root slot.
            if not 0 <= found[2] - (target + extent) < 8:
                return False
            root_seen = True

        take = min(count, _PROBE_REFS)
        if ftype in meta.KEY_VECTORS:
            work.extend((target + i * width, width, meta.KEY << 2, target) for i in reversed(range(take)))
            continue
        types = get(target + count * width, take)
        if types is None:
            continue
        work.extend((target + i * width, width, types[i], target) for i in reversed(range(take)))
        if ftype == meta.MAP:
            keys_width = meta.uint(head[width : 2 * width])
            if keys_width not in meta.WIDTHS:
                return False
            keys_at = target - prefix
            keys = keys_at - meta.uint(head[:width])
            if keys < keys_width:
                return False
            keys_head = get(keys - keys_width, keys_width)
            if keys_head is None:
                continue
            keys_count = meta.uint(keys_head)
            if keys_count != count or keys + keys_count * keys_width > size:
                return False
            # Keys are looked at first.
            work.extend((keys + i * keys_width, keys_width, meta.KEY << 2, keys) for i in reversed(range(min(take, 8))))
    return root_seen


def probe(sample: ProbeInput) -> Optional[Match]:
    """STRUCTURE for a map or vector root whose references hold up within a fixed budget."""
    if _walk(sample):
        return Match(Rank.STRUCTURE, "root trailer and offsets at the end of the data", "FlexBuffers data")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.flexbuffers",
    probe=probe,
    label="FlexBuffers data",
    default_load=LoadPolicy("depth", max_depth=16),
    expansion=200,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the FlexBuffers parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.flexbuffers", configure_pparser, INFO)
    registry.register_type(FlexbuffersContext)
    registry.register_type(FlexbuffersParsingState)
