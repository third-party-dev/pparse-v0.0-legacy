from __future__ import annotations

import logging
from typing import Any, Optional, Type

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.lazy.om.meta import HEADER_SIZE, IMOD, PICO, VERSION_2
from thirdparty.pparse.lazy.om.state import OmParsingStart, OmParsingState, choose_table, decode_header


@pparse.parser_factory("thirdparty.pparse.lazy.om")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:

    class Parser(pparse.Parser):


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.endswith(".om")


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(4) in (IMOD, PICO)


        def make_root_node(
            self,
            parent: Optional[pparse.Node] = None,
            init_state: Type[OmParsingState] = OmParsingStart,
            ctx_args: dict[str, Any] = {},
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent, ctx_class=pparse.NodeContext, ctx_args=ctx_args)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "om") -> None:
            super().__init__(source, id, OmParsingState)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """Huawei OM: ``IMOD`` with a partition table that fits (STRUCTURE), ``PICO`` (SVP), or an ``.om`` name."""
    head = sample.head
    if head[:4] == IMOD and len(head) >= HEADER_SIZE + 4:
        header = decode_header(head[:HEADER_SIZE])
        start = header["headsize"]
        count = int.from_bytes(head[start : start + 4], "little") if start + 4 <= len(head) else 0
        room = None if sample.size is None else sample.size - start
        if 0 < count <= 32 and choose_table(head[start : start + 8 + 24 * count], count, room)[0] is not None:
            label = "OM model" if header["version"] < VERSION_2 else f"OM model, platform {header['platform_version'] or '?'}"
            return Match(Rank.STRUCTURE, f"magic IMOD, version {header['version']:#x}, {count} partitions", label)
    if head[:4] == IMOD:
        return Match(Rank.MAGIC, "magic IMOD", "OM model")
    if head[:4] == PICO and len(head) >= 32:
        size, param_size, param_offset = (int.from_bytes(head[i : i + 4], "little") for i in (8, 12, 16))
        if sample.size is None or size == sample.size:
            return Match(Rank.STRUCTURE if param_offset >= 32 and param_offset + param_size <= size else Rank.MAGIC, "magic PICO", "OM SVP model")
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
