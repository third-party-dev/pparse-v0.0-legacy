from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.json.node import NodeContext as JsonContext
from thirdparty.pparse.lazy.json.state import JsonParsingStart, JsonParsingState


@pparse.parser_factory("thirdparty.pparse.lazy.json")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):
        CONTEXT_CLASS = JsonContext
        # Accept NaN, Infinity and -Infinity, which are not JSON but which some producers write.
        allow_nan = bool(kwargs.get("allow_nan", False))


        # RULE: Parser knows extensions
        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            for ext in [".json"]:
                if fname.endswith(ext):
                    return True
            return False


        # RULE: Parser knows magic
        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[JsonParsingState] = JsonParsingStart,
            ctx_args: Dict[str, Any] = {},
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            from thirdparty.pparse.lazy.json.node import NodeContext

            root = pparse.Node(self._source.open(), self, parent=parent, ctx_class=NodeContext, ctx_args=ctx_args)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "json") -> None:
            super().__init__(source, id, JsonParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.json") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)


        def apply_node_value(self, node: pparse.Node, value: Any) -> None:
            ctx = node.ctx()

            if ctx.key():
                log.debug(f"apply_val: Inside map, unset keyreg, set value ({value})")
                node._value[ctx.key()] = value
                ctx.set_key(None)

            elif callable(getattr(node._value, "append", None)):
                log.debug(f"apply_val: Inside arr, append value ({value})")
                node._value.append(value)

            elif isinstance(node._value, dict) and ctx.key() is None:
                log.debug(f"apply_val: Inside map, setting key reg ({value})")
                ctx.set_key(value)

            else:
                log.debug(f"apply_val: Top level or on-demand loading, set value ({value})")
                # breakpoint()
                # Note: This implicitly covers the root node case.
                node._value = value


        def new_array_node(self, parent: pparse.Node) -> pparse.Node:
            return self.new_node(parent, value=[])


        def new_map_node(self, parent: pparse.Node) -> pparse.Node:
            return self.new_node(parent, value={})

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """JSON: a document starting with ``{`` or ``[`` (MAGIC), or just a ``.json`` name (EXTENSION)."""
    if sample.first_byte() in (b"{", b"["):
        return Match(Rank.MAGIC, "starts with { or [", "JSON document")
    if sample.suffix == ".json":
        return Match(Rank.EXTENSION, "extension .json", "JSON document")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.json",
    probe=probe,
    label="JSON document",
    default_load=LoadPolicy("depth", max_depth=16),
    expansion=50,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the JSON parser and its classes with ``registry``."""
    from thirdparty.pparse.lazy.json.node import NodeContext

    registry.register_parser("thirdparty.pparse.lazy.json", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(JsonParsingState)
