"""Cambricon CNRT offline models (``.cambricon``): compiled code for one accelerator. Two layouts share only the name.

Value of the root (result key ``cambricon``; offsets count from the file's start)::

    variant "text" (``cambricon_offlineV1...``):
        version, blobs: [{name, dims, address, device_bytes}], table: offset, end,
        segments: [{index, kind: "data" | "code", address, offset, nbytes, data: Node (UNLOADED)}]
    variant "binary" (``\\x7fMEF``):
        version ("2020-03-30"), version_known, version_field, function_count, name, level, builds: [{number, commit, flags}] | None,
        table, rows: [[offset, size]], end,
        functions: [{index, offset, nbytes, kind: "graph" | "kernel", name, cache_mode, field_4, described,
                     inputs, outputs: [{dims, name, id, data_type, dim_order, quantize_position, quantize_scale}] | None,
                     kernels: [{name, offset, nbytes, sections, header_length, core_version, parallelism, core_limit,
                                inst_data_split, data: Node (UNLOADED)}]}]

See docs/formats/FORMAT-cambricon.md.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cambricon.state import (
    BINARY_MAGIC, GRAPH_TAGS, KERNEL_TAGS, TEXT_MAGIC, VERSIONS, CambriconState, Start, table_offset,
)  # fmt: skip
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.cambricon"
LABEL = "Cambricon offline model"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = sample.head
    if head.startswith(TEXT_MAGIC):
        version = head[:64].split(b"\0")[0].decode("ascii", "replace")
        return Match(Rank.MAGIC, f"magic {version}", LABEL)
    if head.startswith(BINARY_MAGIC):
        table = table_offset(head[4:8])
        first = int.from_bytes(head[table : table + 8], "little")
        marked = table + 16 <= first < len(head) and head[first : first + 4] in (GRAPH_TAGS[0], KERNEL_TAGS[0])
        reason = (
            "magic \\x7fMEF"
            + (", known version" if tuple(head[4:8]) in VERSIONS else "")
            + (", marked first function" if marked else "")
        )
        return Match(Rank.STRUCTURE if marked else Rank.MAGIC, reason, LABEL)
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
