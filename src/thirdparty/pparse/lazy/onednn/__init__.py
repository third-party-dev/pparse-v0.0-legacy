"""oneDNN Graph API graph dump (JSON). See docs/formats/FORMAT-onednn.md.

Value layout: ``{"format": "onednn", "json": <JSON root>, "metadata": {...}}``.
The file is plain JSON, so every byte is in the JSON tree (no regions).
"""

import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, Rank

from .state import Document, OneDnnState

MODULE = "thirdparty.pparse.lazy.onednn"
# The writer starts every dump with these two keys (graph.cpp serialize; 289/289 public dumps).
_HEAD = re.compile(rb'\A\s*\{\s*"version"\s*:\s*"([0-9][0-9.]*)"\s*,\s*"engine_kind"\s*:\s*"(?:cpu|gpu)"')


def probe(sample):
    head = bytes(sample.head).lstrip(b"\xef\xbb\xbf")
    found = _HEAD.match(head)
    if found and b'"fpmath_mode"' in head:
        return Match(
            Rank.STRUCTURE,
            f"oneDNN graph keys, library {found.group(1).decode()}",
            "oneDNN graph dump",
        )
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        def __init__(self, source, id="onednn"):
            super().__init__(source, id, OneDnnState)

        @staticmethod
        def match_magic(cursor):
            return _HEAD.match(bytes(cursor.peek(256))) is not None

        @staticmethod
        def match_extension(fname):
            return bool(fname) and fname.lower().endswith(".json")

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={"format": "onednn"}, state=Document)

    return Parser


def register(registry):
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(
            MODULE,
            probe=probe,
            label="oneDNN graph dump",
            supersedes=("thirdparty.pparse.lazy.json",),
            default_load=LoadPolicy("depth", max_depth=64),
        ),
    )
    registry.register_type(OneDnnState)
