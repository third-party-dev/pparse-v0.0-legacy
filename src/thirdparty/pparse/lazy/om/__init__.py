from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.om.state import OmParsingHeader, OmParsingState

'''
OM doesn't have a clear specification. What I'm comfortable building out:

States:
  - header     NodeMap
    - TBD: primary header
    - TBD: header extension
  - partition table    NodeArray
    - partition          NodeMap
      - model_def        NodeMap
        - model_def header   NodeMap
        - model_def protobuf
        - type, size, offset
        - raw_data

      - [other partitions]
        - type, size, offset
        - raw_data
'''


@pparse.parser_factory("thirdparty.pparse.lazy.om")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".om"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[OmParsingState] = OmParsingHeader,
            ctx_args: dict[str, Any] = {},
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(
                self._source.open(),
                self,
                default_value={},
                parent=parent,
                ctx_class=pparse.NodeContext,
                ctx_args=ctx_args,
            )
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "om") -> None:
            super().__init__(source, id, OmParsingState)


        def new_map_node(self, node: pparse.Node) -> pparse.Node:
            return self.new_node(node, value={})


        def new_array_node(self, node: pparse.Node) -> pparse.Node:
            return self.new_node(node, value=[])

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """Huawei OM: ``IMOD`` magic, or an ``.om`` name."""
    if sample.head[:4] == b"IMOD":
        return Match(Rank.MAGIC, "magic IMOD", "OM model")
    if sample.suffix == ".om":
        return Match(Rank.EXTENSION, "extension .om", "OM model")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.om",
    probe=probe,
    label="OM model",
    default_load=LoadPolicy("depth", max_depth=32),
    partial_ok=True,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the OM parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.om", configure_pparser, INFO)
    registry.register_type(OmParsingState)
