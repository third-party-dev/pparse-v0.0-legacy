"""Lazy reader for ELF headers, sections, symbols and provenance."""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.cuda_fatbin.container import CudaChildren
from thirdparty.pparse.lazy.elf import meta
from thirdparty.pparse.lazy.elf.node import ElfContext
from thirdparty.pparse.lazy.elf.state import ElfParsingHeader, ElfParsingState
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.elf"


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        CONTEXT_CLASS = ElfContext

        def __init__(self, source: pparse.Extraction, id: str = "elf") -> None:
            super().__init__(source, id, ElfParsingState)
            self._window: Optional[SourceWindow] = None
            self._strings: dict[tuple, str] = {}
            self._string_blocks: dict[tuple, bytes] = {}
            self._unterminated: dict[tuple, int] = {}

        def window(self) -> SourceWindow:
            if self._window is None:
                self._window = SourceWindow(self.source())
            return self._window

        @staticmethod
        def match_extension(fname: str) -> bool:
            return False

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(meta.MAGIC)) == meta.MAGIC

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=ElfParsingHeader)

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.elf") -> pparse.Parser:
            """Parse a reader, optionally linked to an enclosing extraction."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    if not sample.head.startswith(meta.MAGIC):
        return None
    fields = meta.peek_header(sample.head)
    if fields is None or any(meta.header_problems(fields)):
        reason = "ELF magic"
        if len(sample.head) > 6:
            version = sample.head[6]
            reason += f", ident v{version}"
            if fields is not None and fields["e_version"] != version:
                reason += f", header v{fields['e_version']}"
        return Match(Rank.MAGIC, reason, "ELF")
    order = "LE" if fields["byteorder"] == "little" else "BE"
    reason = f"ELF{fields['class']} {order} {fields['type_name']} {fields['machine_name']} v{fields['e_version']}"
    return Match(Rank.STRUCTURE, reason, "ELF")


INFO = ParserInfo(
    MODULE,
    probe=probe,
    label="ELF",
    # The flat root has required header tables and optional section contents at depth 1.
    default_load=LoadPolicy("depth", max_depth=0),
    partial_ok=True,
    container=CudaChildren((".fatbin",)),
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(ElfContext)
    registry.register_type(ElfParsingState)
