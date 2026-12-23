"""Cambricon CNRT offline models (``.cambricon``): compiled code for one accelerator. Two layouts share only the name.

Value of the root (result key ``cambricon``; offsets count from the file's start)::

    variant "text" (``cambricon_offlineV1...``):
        version, blobs: [{name, dims, address, device_bytes}], table: offset, end,
        segments: [{index, kind: "data" | "code", address, offset, nbytes, data: Node (UNLOADED)}]
    variant "binary" (``\\x7fMEF``):
        version_field, u32_8, name, header_length, body: [offset, size], function_count, end,
        functions: [{name, inputs, outputs: [{dims, fields}], offset, nbytes, data: Node (UNLOADED), described, extent}]

See docs/formats/FORMAT-cambricon.md.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cambricon.state import BINARY_MAGIC, BODY_POINTER, BODY_TAGS, TEXT_MAGIC, CambriconState, Start
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.cambricon"
LABEL = "Cambricon offline model"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = sample.head
    if head.startswith(TEXT_MAGIC):
        version = head[:64].split(b"\0")[0].decode("ascii", "replace")
        return Match(Rank.MAGIC, f"magic {version}", LABEL)
    if head.startswith(BINARY_MAGIC):
        body = int.from_bytes(head[BODY_POINTER : BODY_POINTER + 8], "little")
        marked = BODY_POINTER + 16 <= body < len(head) and head[body : body + 4] == BODY_TAGS[0]
        return Match(Rank.STRUCTURE if marked else Rank.MAGIC, "magic \\x7fMEF" + (" and a marked body" if marked else ""), LABEL)
    if sample.suffix == ".cambricon":
        return Match(Rank.EXTENSION, "extension .cambricon", LABEL)
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "cambricon") -> None:
            super().__init__(source, id, CambriconState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(len(TEXT_MAGIC))).startswith((TEXT_MAGIC, BINARY_MAGIC))

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".cambricon")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    info = ParserInfo(MODULE, probe=probe, label=LABEL, default_load=LoadPolicy("lazy"), partial_ok=True)
    registry.register_parser(MODULE, configure_pparser, info)
    registry.register_type(CambriconState)
