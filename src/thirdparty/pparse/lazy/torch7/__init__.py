"""Lua Torch7 object files (``.t7``, ``torch.save``), binary and ASCII. See docs/formats/FORMAT-torch.md.

Not PyTorch: that is ``lazy/pytorch``. Value layout of the root (result key ``torch7``; offsets are relative to
the extraction start)::

    encoding: "binary" | "ascii", byte_order: "little" | "big" | None, long_size: 8 | 4 | None (undetermined, read as 8),
    value: VALUE,                           # the saved object
    objects: {index: ENTRY},                # in file order; the file refers to an object again by its index
    regions: [opaque]

VALUE is ``None``, a bool, int, float, str (bytes when not UTF-8) or ``{"ref": index}``; objects may refer to each
other in cycles, so they are never nested. ENTRY has ``kind`` and ``offset``, and::

    table:    count, items: [[key VALUE, value VALUE]]
    object:   class, version, fields: VALUE (a table)
    tensor:   class, version, type, shape, strides, storage_offset, storage: VALUE
    storage:  class, version, type, size, data_offset, nbytes, text, data: Node (UNLOADED; ``text``: decimal numbers)
    function: size, data_offset, data: Node (UNLOADED Lua bytecode, never run), upvalues: VALUE
    list:     count, items: [VALUE]         # tds.Vec; tds.Hash is a table with a class

Option ``long_size`` (4 or 8) overrides the detected width of ``long``.
"""

from __future__ import annotations

import re
import struct
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.torch7 import meta
from thirdparty.pparse.lazy.torch7.state import Start, Torch7State
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.torch7"
_NAMES = (".t7", ".th7", ".net")
_ASCII_OBJECT = re.compile(rb"4\n1\n(\d{1,4})\n")
_ASCII_TABLE = re.compile(rb"3\n1\n\d{1,9}\n(?:1\n[-+.\deE]{1,24}|2\n(\d{1,4})\n([^\n]*))\n")


def _class_name(first: bytes, second: Optional[bytes]) -> Optional[str]:
    """The class of ``V <n>`` + name, or of a bare name (files older than class versions)."""
    name = second if re.match(rb"V -?\d+\Z", first) else first
    if not name or not meta.CLASS_NAME.match(name) or b"." not in name:
        return None
    return name.decode()


def sniff(head: bytes) -> Optional[str]:
    """A description when the head decodes as the start of a saved object, else ``None``."""
    match = _ASCII_OBJECT.match(head)
    if match:
        at, names = match.end(), []
        size = int(match.group(1))
        for _ in range(2):
            names.append(head[at : at + size])
            at += size + 1
            line = re.match(rb"(\d{1,4})\n", head[at : at + 6])
            if head[at - 1 : at] != b"\n" or line is None:
                break
            at, size = at + line.end(), int(line.group(1))
        name = _class_name(names[0], names[1] if len(names) > 1 else None)
        return f"ASCII, {name}" if name else None
    match = _ASCII_TABLE.match(head)
    if match:
        return "ASCII, table" if match.group(1) is None or int(match.group(1)) == len(match.group(2)) else None
    if len(head) < 16:
        return None
    for order, label in (("<", "little-endian"), (">", "big-endian")):
        tag, index, size, key = struct.unpack_from(order + "4i", head)
        if index != 1:
            continue
        if tag == meta.TORCH and 0 < size <= 256 and len(head) >= 16 + size:
            first = head[12 : 12 + size]
            size = struct.unpack_from(order + "i", head, 12 + size)[0]
            second = head[16 + len(first) : 16 + len(first) + size] if 0 < size <= 256 else None
            name = _class_name(first, second)
            if name:
                return f"{label} binary, {name}"
        if tag == meta.TABLE and 0 < size < 1 << 28:
            if key == meta.STRING and len(head) >= 20:
                length = struct.unpack_from(order + "i", head, 16)[0]
                text = head[20 : 20 + length]
                if 0 < length <= 256 and len(text) == length and text.isascii() and text.decode("ascii").isprintable():
                    return f"{label} binary, table"
            if key == meta.NUMBER and len(head) >= 28 and struct.unpack_from(order + "d", head, 16)[0] == 1.0:
                return f"{label} binary, table"
    return None


def probe(sample: ProbeInput) -> Optional[Match]:
    """The first object decodes: STRUCTURE for a class name, or for a table in a file with a Torch7 name."""
    found = sniff(bytes(sample.head[:4096]))
    named = sample.name.lower().endswith(_NAMES)
    if found:
        rank = Rank.STRUCTURE if named or not found.endswith("table") else Rank.MAGIC
        return Match(rank, f"Torch7 object ({found})", "Torch7 object")
    if sample.name.lower().endswith((".t7", ".th7")) and sample.head[:2] != b"PK":
        return Match(Rank.EXTENSION, "Torch7 name", "Torch7 object")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(long_size: Optional[int] = None, **kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "torch7") -> None:
            super().__init__(source, id, Torch7State)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return sniff(bytes(cursor.peek(4096))) is not None

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(_NAMES)

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label="Torch7 object", default_load=LoadPolicy("lazy"), partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(Torch7State)
