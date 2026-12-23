"""Pickled ``nolearn.lasagne.NeuralNet`` models. See docs/formats/FORMAT-lasagne.md.

Value layout of the root (result key ``lasagne``): ``{pickle: Node (lazy/pickle), regions}``. The object tree is
built by the non-executing pickle interpreter; the view projects layers and parameters from it.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import LasagneState, Start

MODULE = "thirdparty.pparse.lazy.lasagne"
# The root class reference, as protocols 0-3 (GLOBAL) and 4+ (two unicode strings) write it.
_GLOBAL = b"cnolearn.lasagne.base\nNeuralNet\n"
_STACK = (b"\x14nolearn.lasagne.base", b"\x09NeuralNet")


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    if _GLOBAL in head or (head[:1] == b"\x80" and all(part in head for part in _STACK)):
        return Match(Rank.STRUCTURE, "pickle of nolearn.lasagne.base.NeuralNet", "Lasagne model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "lasagne") -> None:
            super().__init__(source, id, LasagneState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _GLOBAL in bytes(cursor.peek(256))

        @staticmethod
        def match_extension(fname: str) -> bool:
            return False  # .pkl and .joblib say nothing about the class

        def make_root_node(self, parent: Optional[pparse.Node] = None) -> pparse.Node:
            return self.new_node(parent, reader=self.source().open(), value={}, state=Start)

    return Parser


def register(registry: pparse.TypeRegistry) -> None:
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="Lasagne model",
            supersedes=("thirdparty.pparse.lazy.pickle",),
            default_load=LoadPolicy("full"),
        ),
    )
    registry.register_type(LasagneState)
