"""TensorFlow protobuf files: SavedModel, MetaGraphDef, GraphDef (binary, text, memory-mapped) and fingerprints.

See docs/formats/FORMAT-tf.md. Value layout of the root (result key ``tf``; offsets are relative to the extraction start)::

    kind: "saved_model" | "meta_graph" | "graph" | "fingerprint"
    encoding: "binary" | "text" | "memmapped"
    message: Node                 # a protobuf (or protobuf_text) parse
    elements: [{name, offset, length}]     # memmapped only: the directory, in file order
    directory: int                # memmapped only: its offset

Large ``bytes`` fields (tensor data) stay unloaded. Checkpoints (``.index``) are read by ``lazy/tf_table``.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import ROOT_GRAPH, Start, TfState, directory_offset, message_kind, text_kind

MODULE = "thirdparty.pparse.lazy.tf"
LABELS = {
    "saved_model": "TensorFlow SavedModel", "meta_graph": "TensorFlow MetaGraphDef", "graph": "TensorFlow GraphDef",
    "fingerprint": "TensorFlow SavedModel fingerprint",
}


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    kind = message_kind(head, sample.size, sample.name)
    if kind is not None:
        return Match(Rank.STRUCTURE, "fields of the message fit the head", LABELS[kind])
    kind = text_kind(head)
    if kind is not None:
        return Match(Rank.STRUCTURE, "field names of the message", LABELS[kind] + " (text)")
    tail = bytes(sample.tail or b"") or (head if sample.size == len(head) else b"")
    if sample.size and directory_offset(tail, sample.size) is not None and ROOT_GRAPH in tail:
        return Match(Rank.STRUCTURE, "directory offset at the end and a root graph entry", "TensorFlow memory-mapped GraphDef")
    if sample.suffix in (".pbmm", ".graphdef"):
        return Match(Rank.EXTENSION, f"extension {sample.suffix}", LABELS["graph"])
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "tf") -> None:
            super().__init__(source, id, TfState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".graphdef", ".pbmm"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE, probe=probe, label="TensorFlow model", supersedes=("thirdparty.pparse.lazy.protobuf_text",),
            default_load=LoadPolicy("depth", max_depth=64), partial_ok=True,
        ),
    )
    registry.register_type(TfState)
