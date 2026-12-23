#!/usr/bin/env python3

from __future__ import annotations

import io
import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.pickle.state import PickleParsingPickleStream, PickleParsingState
from thirdparty.pparse.lazy.pickle.node import Node


@pparse.parser_factory("thirdparty.pparse.lazy.pickle")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    """Build the pickle ``Parser`` class.

    Options:
        keep_history: Record every opcode (as an ``OpNode``) in each stream
            context's ``history`` (default ``True``). Disable for large pickles.
        single_stream: Stop at the first STOP (used for embedded NPY payloads).
        max_streams: Stop after this many pickles (0: read to the end; legacy PyTorch files put
            raw storages after their fifth pickle).
        defer_bytes: Longer ``bytes`` payloads are left unloaded (default 65536; 0 reads everything).
        joblib: Read the numpy arrays joblib writes inline after a
            ``joblib.numpy_pickle.NumpyArrayWrapper`` (default ``True``; TASK-101). The
            wrapper is recognised by its module and class name only: nothing is imported or
            called. With ``False`` such files stop at the first array, as before.
    """

    keep_history = bool(kwargs.get('keep_history', True))
    joblib = bool(kwargs.get('joblib', True))
    single_stream = bool(kwargs.get('single_stream', False))
    max_streams = int(kwargs.get('max_streams', 0))
    # bytes payloads longer than this are not read during the parse: the VM stack holds an unloaded node over
    # the payload range (0 disables; plan D4 of Beads yannt-l10).
    defer_bytes_option = int(kwargs.get('defer_bytes', 64 * 1024))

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
            self.joblib = joblib
            self.single_stream = single_stream
            self.max_streams = max_streams
            self.defer_bytes = defer_bytes_option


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

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """pickle: protocol 2+ header (``\\x80`` + protocol, then an opcode) or a pickle extension."""
    head = sample.head
    if len(head) >= 3 and head[0] == 0x80 and 2 <= head[1] <= 5:
        label = "Python pickle"
        if sample.suffix in (".pdparams", ".pdopt"):
            label = "PaddlePaddle state dict (pickle)"
        elif sample.name.endswith(".pdiparams.info"):
            label = "PaddlePaddle param info (pickle)"
        options = {"joblib": False, "single_stream": True} if sample.container == "thirdparty.pparse.lazy.numpy" else {}
        return Match(Rank.MAGIC, f"PROTO {head[1]}", label, options)
    if sample.suffix in (".pkl", ".pickle"):
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", "Python pickle")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.pickle",
    probe=probe,
    label="Python pickle",
    default_load=LoadPolicy("full", max_nodes=2_000_000),
    extensions=(".pkl", ".pickle"),
    expansion=100,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the pickle parser and its classes with ``registry``."""
    from thirdparty.pparse.lazy.pickle.node import (
        JoblibArrayNode,
        MarkNode,
        NewNode,
        NodeVmContext,
        OpNode,
        PersistentNode,
        PickleNode,
        ReduceNode,
    )

    registry.register_parser("thirdparty.pparse.lazy.pickle", configure_pparser, INFO)
    for cls in (Node, PickleNode, OpNode, MarkNode, JoblibArrayNode, PersistentNode, ReduceNode, NewNode, NodeVmContext):
        registry.register_type(cls)
    registry.register_type(PickleParsingState)
