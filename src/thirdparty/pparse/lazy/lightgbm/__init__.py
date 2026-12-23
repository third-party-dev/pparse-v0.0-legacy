"""LightGBM text models (``Booster.save_model``). See docs/formats/FORMAT-lightgbm.md.

Value layout of the root (result key ``lightgbm``)::

    format, version, header: {key: str | True}, tree_sizes: [int], trees_offset,
    trees: [Node]           # one per ``Tree=N`` block, unloaded until asked for
    feature_importances: {name: int}, parameters: {name: str}, parser: [str],
    pandas_categorical: str (raw JSON), regions: []   # text format: every byte is a line that was parsed

A tree node's value is ``{key: list | int | float}`` (see ``state.TREE_KEYS``).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import LightGbmState, Signature

MODULE = "thirdparty.pparse.lazy.lightgbm"
MAGIC = b"tree\n"


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    for newline in (b"\n", b"\r\n"):
        if head.startswith(b"tree" + newline + b"version=v"):
            version = head.split(newline, 2)[1][len(b"version=") :].decode("ascii", "replace")
            rank = Rank.STRUCTURE if newline + b"num_class=" in head else Rank.MAGIC
            return Match(rank, f"LightGBM text model {version}", "LightGBM model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "lightgbm") -> None:
            super().__init__(source, id, LightGbmState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(5)) == MAGIC

        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith((".txt", ".model"))

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={"format": "lightgbm"}, state=Signature)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="LightGBM model", default_load=LoadPolicy("lazy"), partial_ok=True),
    )
    registry.register_type(LightGbmState)
