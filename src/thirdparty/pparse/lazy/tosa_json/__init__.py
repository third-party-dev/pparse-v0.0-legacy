"""TOSA graphs in their ``flatc --json`` rendering (Netron opens these as ``.json``). See FORMAT-tosa.md."""

import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tosa_json.state import Document, TosaJsonState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, Rank

MODULE = "thirdparty.pparse.lazy.tosa_json"
_START = re.compile(rb"\s*\{")


def probe(sample):
    """A JSON object with ``version._major`` and ``regions`` (Netron's test for the JSON form)."""
    head = bytes(sample.head).removeprefix(b"\xef\xbb\xbf")
    if not _START.match(head):
        return None
    window = head + bytes(sample.tail)
    if b'"regions"' in window and b'"version"' in window and b'"_major"' in window and b'"blocks"' in window:
        return Match(Rank.STRUCTURE, "JSON with version._major, regions and blocks", "TOSA graph (JSON)")
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        def __init__(self, source, id="tosa_json"):
            super().__init__(source, id, TosaJsonState)

        @staticmethod
        def match_extension(fname):
            return bool(fname) and fname.lower().endswith(".json")

        @staticmethod
        def match_magic(cursor):
            return _START.match(bytes(cursor.peek(256))) is not None

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={"format": "tosa-json"}, state=Document)

    return Parser


def register(registry):
    registry.register_parser(
        MODULE,
        configure_pparser,
        ParserInfo(MODULE, probe=probe, label="TOSA graph (JSON)", supersedes=("thirdparty.pparse.lazy.json",), default_load=LoadPolicy("depth", max_depth=64)),
    )
    registry.register_type(TosaJsonState)
