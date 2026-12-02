"""Progressive 7z parser (PLAN-7z), phase 1: plain headers, listing, Copy folders readable.

Value layout::

    root (key "7z"): {"signature": {"version", "start_crc_ok", "next_header": {"offset", "size", "crc"}},
                      "base", "expected_size", "header_encoded", "header_crc_ok", "pack": {"pos", "sizes", "crcs"},
                      "folders": [...], "files": [...]}
    folder: {"coders": [{"id", "name", "engine", "props", "in", "out"}], "bind_pairs": [(in, out)], "packed": [in idx],
             "unpack_sizes", "unpack_size", "crc", "pack_streams": [(offset, size)], "supported", "solid_files"}
    file: {"index", "name", "size", "crc", "empty_stream", "empty_file", "is_dir", "anti", "mtime", "ctime", "atime",
           "attributes", "mode", "start_pos", "folder", "offset_in_folder", "data_child", "status"}

``data_child`` indexes ``extraction.children()`` (a ``Slice`` of the archive). Statuses: ``ok``,
``empty``, ``dir``, ``anti``, ``unsupported`` (its folder needs a coder this parser cannot run yet),
``missing`` (its packed data is not all there). Folders keep their bind pairs: a reader follows the
graph; coder order is not assumed.

A cut archive (the data ends before its header) is **recovered** unless ``recover=False``: the
packed data from byte 32 is decoded as LZMA2, LZMA1 (7-Zip defaults) or Copy, the first that
yields 4 KiB, into a ``Derived`` child ``<archive>#recovered`` (``root["recovered"]`` =
``{"method", "child"}``; ``root["truncated"]``). The parse still raises ``EndOfDataException`` (more
may come); a later complete parse drops the recovered child.

Options: ``max_header`` (largest next header accepted, default 64 MiB), ``recover`` (default true),
``recover_dict_max`` (dictionary size tried when recovering, default 64 MiB).
"""

from __future__ import annotations

from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.sevenzip import meta
from thirdparty.pparse.lazy.sevenzip.container import SevenZipContainer
from thirdparty.pparse.lazy.sevenzip.state import DEFAULT_MAX_HEADER, SevenZipParsingSignature, SevenZipParsingState
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank


@pparse.parser_factory("thirdparty.pparse.lazy.sevenzip")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    max_header_opt = int(kwargs.get("max_header", DEFAULT_MAX_HEADER))
    recover_opt = bool(kwargs.get("recover", True))
    dict_max_opt = int(kwargs.get("recover_dict_max", meta.RECOVER_DICT_MAX))

    class Parser(pparse.Parser):
        max_header = max_header_opt
        recover = recover_opt
        recover_dict_max = dict_max_opt


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and fname.lower().endswith(".7z")


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return cursor.peek(len(meta.SIGNATURE)) == meta.SIGNATURE


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[SevenZipParsingState] = SevenZipParsingSignature
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "7z") -> None:
            super().__init__(source, id, SevenZipParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.7z") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """7z: signature, version major 0 and a valid start CRC (STRUCTURE); the signature alone (MAGIC)."""
    head = sample.head
    if head[:6] != meta.SIGNATURE:
        return None
    if len(head) >= meta.SIGNATURE_LEN:
        try:
            if meta.parse_signature(head[: meta.SIGNATURE_LEN])["start_crc_ok"]:
                return Match(Rank.STRUCTURE, "7z signature header with valid CRC", "7z archive")
        except pparse.UnsupportedFormatException:
            return None
    return Match(Rank.MAGIC, "7z signature", "7z archive")


INFO = ParserInfo(
    "thirdparty.pparse.lazy.sevenzip",
    probe=probe,
    label="7z archive",
    default_load=LoadPolicy("lazy"),
    partial_ok=True,
    container=SevenZipContainer(),
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the 7z parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.sevenzip", configure_pparser, INFO)
    registry.register_type(SevenZipParsingState)
