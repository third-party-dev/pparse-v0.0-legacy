"""ESP-DL models (``.espdl``). See docs/formats/FORMAT-espdl.md.

Value layout of the root (result key ``espdl``)::

    format: "EDL1" | "EDL2" | "PDL1" | "PDL2" | "PDL3"
    package_version, package_size, sha256        # PDL3 only
    models: [{name, format, offset, encrypted, data_offset, data_length, model: Node | None}]
    regions: [{kind: "encrypted" | "trailing", name, offset, length, evidence}]

``model`` is a flatbuffers parse of ``espdl.Model`` over its own child extraction. Offsets are relative to
the start of the file.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import EspdlState, Header, MAGICS

MODULE = "thirdparty.pparse.lazy.espdl"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:64])
    magic = head[:4]
    if magic not in MAGICS:
        return None
    reason = f"magic {magic.decode()}"
    if magic[:1] == b"E" and len(head) >= 12:
        mode = int.from_bytes(head[4:8], "little")
        length = int.from_bytes(head[8:12], "little")
        if mode <= 1 and (sample.size is None or length <= sample.size):
            return Match(Rank.STRUCTURE, reason + " and data length", "ESP-DL model")
    if magic == b"PDL3" and len(head) >= 24:
        if sample.size is None or int.from_bytes(head[20:24], "little") <= sample.size:
            return Match(Rank.STRUCTURE, reason + " and package size", "ESP-DL model package")
    return Match(Rank.MAGIC, reason, "ESP-DL model")


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "espdl") -> None:
            super().__init__(source, id, EspdlState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(4)) in MAGICS

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".espdl")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="ESP-DL model", default_load=LoadPolicy("depth", max_depth=64), partial_ok=True),
    )
    registry.register_type(EspdlState)
