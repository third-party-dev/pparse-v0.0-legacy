#!/usr/bin/env python3

from __future__ import annotations

import io
import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pickle.state import PickleParsingPickleStream, PickleParsingState
from thirdparty.pparse.lazy.pickle.node import Node


@pparse.parser_factory("thirdparty.pparse.lazy.pickle")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    """Build the pickle ``Parser`` class.

    Options:
        keep_history: Record every opcode (as an ``OpNode``) in each stream
            context's ``history`` (default ``True``). Disable for large pickles.
    """

    keep_history = bool(kwargs.get('keep_history', True))

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            if not fname:
                return False
            # for ext in ['.onnx']:
            for ext in [".pkl"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[PickleParsingState] = PickleParsingPickleStream
        ) -> Node:
            init_state = self._init_state_as_cls(init_state)

            root = Node(self._source.open(), self, default_value=[], parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "pkl") -> None:
            super().__init__(source, id, PickleParsingState)
            self.keep_history = keep_history


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.pkl") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)


        @staticmethod
        def from_bytesio(
            bytes_io: io.BytesIO,
            parent: Optional[Any] = None,
            provenance: Optional[pparse.Provenance] = None,
            name: str = "data.pkl",
        ) -> pparse.Parser:
            """Create a parser over an in-memory buffer.

            Args:
                bytes_io: The pickle bytes.
                parent: Optional parent ``Node``/``Extraction``; links the new extraction as a child.
                provenance: How the buffer was derived (required with ``parent``,
                    e.g. ``Derived`` for an inflated zip entry).
                name: Extraction name.
            """
            data_source = pparse.BytesIoData(bytes_io=bytes_io)
            data_range = pparse.Range(data_source.open(), data_source.length)
            extraction = pparse.BytesExtraction.for_reader(name, data_range, parent=parent, provenance=provenance)
            return Parser(extraction)


        def _end_container_node(self, node: pparse.Node) -> None:
            ctx = node.ctx()
            parent = ctx._parent
            if parent:
                log.debug(f"end_container (off:{ctx.tell()}): Backtracking to parent {parent}.")

                # Set the end pointer to advance parent past field.
                ctx.mark_end(node)

                # In parent, fast forward past the bit we just parsed.
                parent.ctx().seek(ctx._end)

                # # Kill ctx (hopefully reclaiming memory).
                # node.clear_ctx()

                # # Set current node to parent.
                # self.current = parent


        def scan_data(self) -> pparse.Parser:
            # Do the opcodes first.
            try:
                while True:
                    # While not end of data, keep parsing via states.
                    self.current.ctx().state().parse_data(self, self.current.ctx())
            except pparse.EndOfNodeException:
                pass
            except pparse.EndOfDataException:
                pass
            except pparse.UnsupportedFormatException:
                raise

            # TODO: Do all the children.

            return self

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    """Register the pickle parser and its classes with ``registry``."""
    from thirdparty.pparse.lazy.pickle.node import (
        MarkNode,
        NewNode,
        NodeVmContext,
        OpNode,
        PersistentNode,
        PickleNode,
        ReduceNode,
    )

    registry.register_parser("thirdparty.pparse.lazy.pickle", configure_pparser)
    for cls in (Node, PickleNode, OpNode, MarkNode, PersistentNode, ReduceNode, NewNode, NodeVmContext):
        registry.register_type(cls)
    registry.register_type(PickleParsingState)
