"""Static Java Object Serialization version-5 parser."""

from __future__ import annotations

from typing import Any

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.java_serialization import layout
from thirdparty.pparse.lazy.java_serialization.state import MAX_PAYLOAD, JavaStart, JavaState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

MODULE = "thirdparty.pparse.lazy.java_serialization"


def probe(sample: ProbeInput) -> Match | None:
    head = sample.head[:4096]
    if not head.startswith(layout.MAGIC):
        return None
    structured, name = layout.structure(head)
    label = "Java Object Serialization v5"
    if name and name.startswith("weka."):
        label += f" ({name})"
    if structured:
        return Match(Rank.STRUCTURE, "Java stream v5 and bounded root record", label)
    return Match(Rank.MAGIC, "Java stream v5 header", label)


@pparse.parser_factory(MODULE)
def configure_pparser(
    collection_profile: bool = False, max_records: int = 100_000, defer_bytes: int = 64 << 10,
) -> type[pparse.Parser]:
    if not 0 < max_records <= 100_000 or not 0 <= defer_bytes <= MAX_PAYLOAD:
        raise ValueError("invalid Java serialization limits")

    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "java_serialization") -> None:
            super().__init__(source, id, JavaState)
            self.collection_profile = collection_profile
            self.max_records = max_records
            self.defer_bytes = defer_bytes

        @staticmethod
        def match_extension(fname: str) -> bool:
            return fname.lower().endswith((".ser", ".model", ".bsi"))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(4) == layout.MAGIC

        def make_root_node(self, parent: pparse.Node | None = None, init_state: type[JavaState] = JavaStart) -> pparse.Node:
            reader = self.source().open()
            if not isinstance(reader, pparse.Range):
                reader = pparse.Range.open_ended(reader)
            return self.new_node(parent, reader=reader, state=init_state, value=dict(records=[], roots=[]))

        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Any = None, name: str = "data.ser") -> pparse.Parser:
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


INFO = ParserInfo(MODULE, probe=probe, label="Java serialization", partial_ok=True, default_load=LoadPolicy("lazy"))


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(MODULE, configure_pparser, INFO)
    registry.register_type(JavaState)
