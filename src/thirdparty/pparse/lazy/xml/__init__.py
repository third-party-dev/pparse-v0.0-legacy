import logging
from typing import Optional

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank
from thirdparty.pparse.utils import decode_utf8_partial
from thirdparty.pparse.lazy.xml.node import NodeContext
from thirdparty.pparse.lazy.xml.state import (
    XmlParsingBom,
    XmlParsingState,
)


@pparse.parser_factory("thirdparty.pparse.lazy.xml")
def configure_pparser(**kwargs):

    class Parser(pparse.Parser):
        CONTEXT_CLASS = NodeContext


        @staticmethod
        def match_extension(fname: str):
            if not fname:
                return False
            for ext in [".xml"]:
                if fname.endswith(ext):
                    return True
            return False


        @staticmethod
        def match_magic(cursor: pparse.Cursor):
            # TODO: Implement.
            return False


        def make_root_node(self, parent: pparse.Node = None, init_state=XmlParsingBom):

            init_state = self._init_state_as_cls(init_state)

            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent, ctx_class=NodeContext)
            root.ctx()._init_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "xml"):
            super().__init__(source, id, XmlParsingState)

            # UTF-8 is the only encoding parsed so far (the UTF-16/32 states reject the input).
            # Set here, not by a state: a parser rebuilt from saved XML state runs no state
            # before it decodes.
            self.encoding = "utf-8"
            self.partial_decode = decode_utf8_partial
            self._max_char_size = 4


        def max_char_bytes(self, char_count):
            return char_count * self._max_char_size


        def decoded_peek(self, reader, char_count, minimum=0, what=""):
            """Peek and decode up to ``char_count`` characters; require at least ``minimum``.

            Returns ``(text, byte_length)``. Raises the standard ``EndOfDataException``
            (via ``NodeContext.not_enough``) when fewer than ``minimum`` characters are available.
            """
            text, bytes_len = self.partial_decode(reader.peek(self.max_char_bytes(char_count)))
            if len(text) < minimum:
                raise reader.not_enough(minimum, len(text), what, unit="characters")
            return text, bytes_len


        @staticmethod
        def from_reader(reader: pparse.Reader, parent=None, name: str = "data.xml"):
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            extraction = pparse.BytesExtraction.for_reader(name, reader, parent=parent)
            return Parser(extraction)


        def encoded_skip(self, reader, unicode_str):
            reader.skip(len(unicode_str.encode(self.encoding)))


        def encoded_len(self, unicode_str):
            # TODO: This feels wrong.
            return len(unicode_str.encode(self.encoding))


        def new_list_node(self, parent):
            return self.new_node(parent, value=[])


        def new_map_node(self, parent):
            return self.new_node(parent, value={})


        def new_data_node(self, parent):
            return self.new_node(parent)

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """XML: ``<?xml`` declaration or a document starting with ``<`` (MAGIC)."""
    head = sample.head.lstrip(b" \t\r\n\xef\xbb\xbf")
    if head.startswith(b"<?xml"):
        return Match(Rank.MAGIC, "XML declaration", "XML document")
    if head[:1] == b"<" and head[1:2].isalpha():
        return Match(Rank.MAGIC, "starts with an element", "XML document")
    return None


INFO = ParserInfo(
    "thirdparty.pparse.lazy.xml",
    probe=probe,
    label="XML document",
    default_load=LoadPolicy("full", max_nodes=1_000_000),
    expansion=50,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the XML (file format) parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.xml", configure_pparser, INFO)
    registry.register_type(NodeContext)
    registry.register_type(XmlParsingState)
