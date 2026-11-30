
# gguf/__init__.py
# Note: gguf lazy parser _initially_ written by LLM. 

from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.gguf.meta import Gguf
from thirdparty.pparse.lazy.gguf.state import (
    GgufParsingHeader,
    GgufParsingTensorNode,
    GgufParsingState,
)

@pparse.parser_factory("thirdparty.pparse.lazy.gguf")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):

        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".gguf"]:
                if fname.endswith(ext):
                    return True
            return False

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(4) == Gguf.MAGIC
        
        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[GgufParsingState] = GgufParsingHeader,
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root
        
        def __init__(self, source: pparse.Extraction, id: str = "gguf") -> None:
            super().__init__(source, id, GgufParsingState)
        
        @staticmethod
        def from_reader(
            reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.gguf"
        ) -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)
        
        def tensor_node_from(self, node: pparse.Node, abs_offset: int, nbytes: int) -> pparse.Node:
            reader = self._source.open()
            reader.seek(abs_offset)
            return self.new_node(node, reader=reader, length=nbytes, state=GgufParsingTensorNode)
        
    return Parser

def probe(sample: ProbeInput) -> Optional[Match]:
    """GGUF: ``GGUF`` magic."""
    if sample.head[:4] == b"GGUF":
        return Match(Rank.MAGIC, "magic GGUF", "GGUF model")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.gguf",
    probe=probe,
    label="GGUF model",
    default_load=LoadPolicy("identify"),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the GGUF parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.gguf", configure_pparser, INFO)
    registry.register_type(GgufParsingState)
