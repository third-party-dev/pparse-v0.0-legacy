from __future__ import annotations

from typing import Any, Optional

import thirdparty.pparse.lib as pparse


class ElfContext(pparse.NodeContext):
    """ELF offsets are relative to the start of the parser's extraction."""

    XML_FIELDS = (
        "kind",
        "index",
        "address",
        "size",
        "count",
        "entsize",
        "done",
        "bits",
        "order",
        "strtab",
        "shndx",
        "alignment",
        "section_count",
        "problems",
        "work",
    )

    def __init__(self, parent: Optional[pparse.Node], reader: pparse.Reader, parser: pparse.Parser) -> None:
        super().__init__(parent, reader, parser)
        self.kind = ""
        self.index = -1
        self.address = 0
        self.size = 0
        self.count = 0
        self.entsize = 0
        self.done = 0
        self.bits = 0
        self.order = ""
        self.strtab: list[int] = []
        self.shndx: list[int] = []
        self.alignment = 4
        self.section_count = 0
        self.problems: list[dict[str, Any]] = []
        self.work: dict[str, Any] = {}

    def layout_field(self, name: str) -> Any:
        """Read a fixed field from the init snapshot after index or values import."""
        if not self.kind and self._init_snapshot is not None:
            return self._init_snapshot.fields.get(name, getattr(self, name))
        return getattr(self, name)
