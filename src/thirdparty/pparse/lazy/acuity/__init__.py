"""Acuity JSON graph parser and identification."""

import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, Rank
from .state import AcuityState, Document

MODULE = 'thirdparty.pparse.lazy.acuity'
_START = re.compile(rb'^\s*\{\s*"(?:MetaData|Layers)"\s*:')


def probe(sample):
    head = bytes(sample.head).removeprefix(b'\xef\xbb\xbf')
    windows = head + bytes(sample.tail)
    if (_START.match(head) and b'"MetaData"' in windows and b'"Layers"' in windows
            and b'"AcuityVersion"' in windows):
        return Match(Rank.STRUCTURE, 'Acuity MetaData, Layers and version keys', 'Acuity graph')
    return None


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs):
    class Parser(pparse.Parser):
        def __init__(self, source, id='acuity'):
            super().__init__(source, id, AcuityState)

        @staticmethod
        def match_extension(fname):
            return bool(fname) and fname.lower().endswith('.json')

        @staticmethod
        def match_magic(cursor):
            return _START.match(bytes(cursor.peek(256))) is not None

        def make_root_node(self, parent=None):
            return self.new_node(parent, reader=self.source().open(), value={'format': 'acuity'}, state=Document)

    return Parser


def register(registry):
    registry.register_parser(MODULE, configure_pparser,
        ParserInfo(MODULE, probe=probe, label='Acuity graph', supersedes=('thirdparty.pparse.lazy.json',),
                   default_load=LoadPolicy('depth', max_depth=64)))
    registry.register_type(AcuityState)
