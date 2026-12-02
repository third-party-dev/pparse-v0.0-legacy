from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.safetensors.state import (
    SafetensorsParsingLength,
    SafetensorsParsingTensorNode,
    SafetensorsParsingState,
)


@pparse.parser_factory("thirdparty.pparse.lazy.safetensors")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".safetensors"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            # TODO: 8 bytes of offset til '}', then '{'.
            return False


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[SafetensorsParsingState] = SafetensorsParsingLength,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            # Current path of pending things.
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "safetensors") -> None:
            super().__init__(source, id, SafetensorsParsingState)


        @staticmethod
        def from_fpath(fpath: str, parent: Optional[Any] = None) -> pparse.Parser:
            """Create a parser over the file at ``fpath``.

            Args:
                fpath: Path of the safetensors file.
                parent: Optional parent ``Node``/``Extraction`` that discovered the
                    file (e.g. a safetensors index); links the extraction as a child
                    with ``File`` provenance.
            """
            data_source = pparse.FileData(path=fpath)
            data_range = pparse.Range(data_source.open(), data_source.length)
            provenance = None
            if parent is not None:
                parent_extraction = parent if isinstance(parent, pparse.Extraction) else parent.ctx().parser().source()
                provenance = pparse.File(fpath, relative_to=parent_extraction)
            extraction = pparse.BytesExtraction.for_reader(fpath, data_range, parent=parent, provenance=provenance)
            return Parser(extraction)


        def tensor_node_from(
            self, tensor_reader: pparse.Reader, node: pparse.Node, header_key: str, header_node: pparse.Node
        ) -> pparse.Node:

            # TODO: I don't like this.
            header_length = node.value['header_length']
            (start, end) = header_node._value['data_offsets']._value
            # Seek to the tensor's data: offsets are relative to the file, which may sit inside another
            # (a tar member, a zip entry), so start from where this extraction begins in its data.
            whole = self.source().open()
            base = whole.start() if isinstance(whole, pparse.Range) else whole.tell()
            tensor_reader.seek(base + 8 + header_length + start)
            # The node covers exactly the tensor's bytes; SafetensorsParsingTensorNode reads them on demand.
            return self.new_node(node, reader=tensor_reader, length=end - start, state=SafetensorsParsingTensorNode)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """safetensors: u64 header length that fits the size, followed by a JSON object (STRUCTURE)."""
    head = sample.head
    if len(head) >= 9:
        header_length = int.from_bytes(head[:8], "little")
        fits = sample.size is None or 8 + header_length <= sample.size
        if 2 <= header_length and fits and head[8:9] == b"{":
            return Match(Rank.STRUCTURE, "u64 header length + JSON header", "safetensors")
    if sample.suffix == ".safetensors":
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
    """Register the safetensors parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.safetensors", configure_pparser, INFO)
    registry.register_type(SafetensorsParsingState)
