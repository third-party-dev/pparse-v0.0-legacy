"""Progressive Safetensors parser.

The root retains the JSON header and a name-to-data-node map under
`tensors`. `tensor_info` describes each tensor, including unresolved ones.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import PROBE_HEAD, LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.safetensors.meta import (
    JSON_WHITESPACE,
    MAX_FILE_OFFSET,
    MAX_HEADER_SIZE,
    header_metadata,
    parse_object,
    tensor_layout,
    tensor_offsets,
)
from thirdparty.pparse.lazy.safetensors.state import (
    SafetensorsParsingLength,
    SafetensorsParsingState,
    SafetensorsTensorContext,
)


@pparse.parser_factory("thirdparty.pparse.lazy.safetensors")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname and fname.lower().endswith(".safetensors"))

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            length = cursor.data().length
            size = None if length is None else length - cursor.tell()
            return _matches_structure(cursor.peek(PROBE_HEAD), size, named=False)

        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[SafetensorsParsingState] = SafetensorsParsingLength,
        ) -> pparse.Node:
            return self.new_node(parent, value={}, reader=self.source().open(), state=init_state)

        def __init__(self, source: pparse.Extraction, id: str = "safetensors") -> None:
            super().__init__(source, id, SafetensorsParsingState)

        @staticmethod
        def from_fpath(fpath: str, parent: Optional[Any] = None) -> pparse.Parser:
            data = pparse.FileData(path=fpath)
            reader = pparse.Range.open_ended(data.open())
            provenance = None
            if parent is not None:
                extraction = parent if isinstance(parent, pparse.Extraction) else parent.ctx().parser().source()
                provenance = pparse.File(fpath, relative_to=extraction)
            return Parser(pparse.BytesExtraction.for_reader(fpath, reader, parent=parent, provenance=provenance))

    return Parser


def _matches_structure(head: bytes, size: Optional[int], named: bool) -> bool:
    if len(head) < 10:
        return False
    length = int.from_bytes(head[:8], "little")
    base = 8 + length
    if not 2 <= length <= MAX_HEADER_SIZE or (size is not None and base > size):
        return False
    raw = head[8:base]
    if not raw.lstrip(JSON_WHITESPACE).startswith(b"{"):
        return False
    if base > len(head):
        # The complete table is beyond the bounded probe. Require descriptor evidence.
        return all(field in raw for field in (b'"dtype"', b'"shape"', b'"data_offsets"'))

    try:
        header = parse_object(raw)
        metadata = header_metadata(header)
        spans = []
        for name, record in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor_offsets(record, (size - base) if size is not None else MAX_FILE_OFFSET - base)
            _, _, _, computed = tensor_layout(record)
            if computed is not None and computed != end - start:
                return False
            spans.append((start, end))
    except ValueError:
        return False

    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            return False
        cursor = end
    return bool(spans or metadata or named) and (size is None or base + cursor == size)


def probe(sample: ProbeInput) -> Optional[Match]:
    named = sample.suffix == ".safetensors"
    if _matches_structure(sample.head, sample.size, named):
        return Match(Rank.STRUCTURE, "bounded JSON tensor header", "safetensors")
    if named:
        return Match(Rank.EXTENSION, "extension .safetensors", "safetensors")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.safetensors",
    probe=probe,
    label="safetensors",
    default_load=LoadPolicy("full"),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser("thirdparty.pparse.lazy.safetensors", configure_pparser, INFO)
    registry.register_type(SafetensorsParsingState)
    registry.register_type(SafetensorsTensorContext)
