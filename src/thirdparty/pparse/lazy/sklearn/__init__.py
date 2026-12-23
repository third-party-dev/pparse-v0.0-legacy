"""Pickled scikit-learn (and hmmlearn, scipy) objects. See docs/formats/FORMAT-sklearn.md.

Value layout of the root (result key ``sklearn``): ``{pickle: Node (lazy/pickle), regions}``. The object tree is
built by the non-executing pickle interpreter; the view projects estimators and arrays from it. joblib files are
pickles with inline arrays, which lazy/pickle reads; compressed ones arrive through the container parsers.
"""

from __future__ import annotations

import io
import pickletools
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

from .state import SklearnState, Start

MODULE = "thirdparty.pparse.lazy.sklearn"
FAMILIES = ("sklearn.", "scipy.", "hmmlearn.", "xgboost.sklearn", "lightgbm.sklearn")
_STRINGS = ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE")
_MAX_OPCODES = 512  # opcodes searched for the first class reference


def first_class(head: bytes) -> Optional[str]:
    """Module of the first class the stream names, read opcode by opcode. Nothing is executed."""
    strings: list = []
    try:
        for count, (opcode, arg, _) in enumerate(pickletools.genops(io.BytesIO(head))):
            if opcode.name in ("GLOBAL", "INST"):
                return str(arg).split(" ", 1)[0]
            if opcode.name == "STACK_GLOBAL":
                return strings[-2] if len(strings) >= 2 else None
            if opcode.name in _STRINGS:
                strings.append(arg)
            if count >= _MAX_OPCODES:
                break
    except Exception:  # genops raises several types on text that is not (or no longer) a pickle
        return None
    return None


def _family(module: Optional[str]) -> bool:
    return bool(module) and f"{module}.".startswith(tuple(f"{f.rstrip('.')}." for f in FAMILIES))


def probe(sample: ProbeInput) -> Optional[Match]:
    head = bytes(sample.head[:4096])
    if head[:1] not in (b"\x80", b"(", b"c", b"]", b"}"):
        return None
    module = first_class(head)
    if _family(module):
        return Match(Rank.STRUCTURE, f"pickle of a {module.split('.')[0]} object", "scikit-learn model")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "sklearn") -> None:
            super().__init__(source, id, SklearnState)

        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return _family(first_class(bytes(cursor.peek(256))))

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
            label="scikit-learn model",
            supersedes=("thirdparty.pparse.lazy.pickle",),
            default_load=LoadPolicy("full"),
        ),
    )
    registry.register_type(SklearnState)
