"""MediaPipe files: model bundles (``.task``) and calculator graphs (``.binarypb``, ``.pbtxt``).

See docs/formats/FORMAT-mediapipe.md. Value layout of the root (result key ``mediapipe``)::

    kind: "bundle" | "graph" | "geometry" | "manifest"
    encoding: "zip" | "binary" | "text"
    message: Node                 # graph, geometry, manifest: a protobuf (or protobuf_text) parse
    members: [{name, offset, length, crc32, child}]      # bundle; offset is relative to the file
    regions: [{kind, name, offset, length, evidence}]    # bundle

``child`` indexes the extraction's children. Members are stored, so each one is a slice of the bundle.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zip.container import ZipContainer, central_directory_names, local_header_names
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import MediapipeState, Start, message_kind, padding_before_header, text_is_graph

MODULE = "thirdparty.pparse.lazy.mediapipe"
LABELS = {"graph": "MediaPipe graph", "geometry": "MediaPipe face geometry metadata", "manifest": "MediaPipe bundle manifest"}


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head)
    if padding_before_header(head) is not None:
        names = central_directory_names(sample) or local_header_names(head)
        models = [name for name in names if name.endswith(".tflite")]
        if sample.suffix == ".task":
            if models or "manifest.pb" in names:
                return Match(Rank.STRUCTURE, "zip with .tflite members and extension .task", "MediaPipe model bundle")
            return Match(Rank.MAGIC, "zip with extension .task", "MediaPipe model bundle")
        if "manifest.pb" in names and models:
            return Match(Rank.STRUCTURE, "zip with manifest.pb and .tflite members", "MediaPipe model bundle")
        return None
    kind = message_kind(head, sample.size, sample.name)
    named = sample.suffix == ".binarypb" or sample.container == MODULE
    if kind is not None and (named or (sample.size is not None and sample.size <= len(head))):
        rank = Rank.STRUCTURE if named else Rank.MAGIC
        return Match(rank, "fields of the message fit the head", LABELS[kind])
    if text_is_graph(head):
        return Match(Rank.STRUCTURE, "node with calculator and streams", "MediaPipe graph (text)")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "mediapipe") -> None:
            super().__init__(source, id, MediapipeState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return False

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".task", ".binarypb"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


class BundleContainer(ZipContainer):
    """Members of a bundle; graphs have none."""

    def entries(self, extraction: pparse.Extraction) -> Any:
        if padding_before_header(bytes(extraction.open().peek(64))) is not None:
            yield from super().entries(extraction)


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="MediaPipe",
            supersedes=("thirdparty.pparse.lazy.zip", "thirdparty.pparse.lazy.protobuf_text"),
            default_load=LoadPolicy("depth", max_depth=64),
            partial_ok=True,
            container=BundleContainer(),
        ),
    )
    registry.register_type(MediapipeState)
