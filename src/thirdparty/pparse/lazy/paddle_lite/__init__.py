"""Paddle Lite optimized models (``.nb``, P5 in docs/formats/FORMAT-paddle.md).

Value layout of the root (result key ``paddle_lite``)::

    format: "paddle_lite", form: "flatbuffers" | "naive",
    meta_version, opt_version, topo_size, topology_offset,
    program: Node                     # flatbuffers ``paddle.lite.fbs.proto.ProgramDesc`` (child extraction)
    # meta_version 2
    params_version, meta_size, header_size, param_count, max_tensor_size, params_header_offset, params_header_size,
    params: [{offset, total_size, fb_offset, desc: Node}]    # ``ParamDesc`` per record (child extraction each)
    # meta_version 1
    combined_offset, combined: Node   # ``CombinedParamsDesc``
    regions: [{kind, name, offset, length, evidence}]   # opaque bytes (naive buffer, trailing bytes)
    problems: [str]
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import HEADER_SIZE, VPMN, Header, PaddleLiteState, read_header

MODULE = "thirdparty.pparse.lazy.paddle_lite"
LABEL = "Paddle Lite model"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:64])
    if head[:4] == VPMN:
        return None
    found = read_header(head)
    if found is None:
        if (sample.suffix or "").lower() == ".nb":
            return Match(Rank.EXTENSION, "extension .nb (legacy naive buffer or unknown)", LABEL)
        return None
    reason = f"meta_version {found['meta_version']}, opt {found['opt_version']}"
    if sample.size is not None and HEADER_SIZE + found["topo_size"] > sample.size:
        return Match(Rank.MAGIC, reason + ", topology beyond the file", LABEL)
    if len(head) >= HEADER_SIZE + 4:
        root = int.from_bytes(head[HEADER_SIZE : HEADER_SIZE + 4], "little")
        if not 4 <= root < found["topo_size"]:
            return Match(Rank.MAGIC, reason + ", implausible FlatBuffers root", LABEL)
    return Match(Rank.STRUCTURE, reason, LABEL)


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "paddle_lite") -> None:
            super().__init__(source, id, PaddleLiteState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return read_header(bytes(cursor.peek(HEADER_SIZE))) is not None

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".nb")

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            value = {"format": "paddle_lite", "regions": [], "problems": []}
            return self.new_node(parent, reader=self.source().open(), value=value, state=Header)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label=LABEL, default_load=LoadPolicy("depth", max_depth=64), partial_ok=True),
    )
    registry.register_type(PaddleLiteState)
