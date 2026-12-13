"""Progressive RAR parser (TASK-1): structure, listing, stored members and compressed members.

Both generations: RAR5 (``Rar!\\x1a\\x07\\x01\\x00``) and RAR 1.5-4.x ("RAR4",
``Rar!\\x1a\\x07\\x00``). Headers come before the data they describe, so the archive is walked
forward and a cut archive keeps every complete header before the cut.

Value layout::

    root (key "rar"): {"format": 5 | 4, "sfx_offset": int,
                       "main": {"offset", "volume", "volume_number", "solid", "locked", "recovery_record",
                                "first_volume", "new_naming"} | None,
                       "headers_encrypted": bool, "entries": [Node], "other_blocks": [{"offset", "type", "flags", "size"}],
                       "end": {"offset", "more_volumes"} | None, "truncated": bool,
                       "runs": [{"index", "entries": [entry index], "offsets": [offset of each entry in the run's output],
                                 "packed": [[offset, size] of each entry's data area], "codec": "rar5"|"rar3"|...,
                                 "dict_size", "solid", "unpacked", "supported": True | "unsupported: <why>"}]}
    entry: {"index", "header_offset", "data_offset", "name", "kind": "file"|"dir"|"symlink"|"hardlink"|"link"|"service",
            "service": name | None, "size": int | None, "packed_size", "known_packed", "crc", "hash", "mtime", "ctime",
            "atime", "attributes", "mode", "host_os", "method": 0..5, "version", "dict_size", "solid",
            "encrypted", "encryption": {...} | None, "split_before", "split_after", "redirect", "owner",
            "file_version", "extra_unparsed", "run": int | None, "offset_in_run",
            "packed_child": int | None, "data_child": int | None, "status"}

``packed_child`` indexes ``extraction.children()``: the entry's data area as stored in the
archive, a ``Slice`` that is never read while parsing. ``data_child`` is the member's own
bytes and is set only when they can be read without a decoder (stored and not encrypted).

Statuses: ``ok``, ``empty``, ``dir``, ``partial`` (the data area is cut), ``split`` (one piece
of a file split over volumes), ``encrypted`` (listed, never decrypted), ``unsupported``
(compressed with a method that has no decoder here, or in a run that cannot be decoded).
Times are seconds since the epoch; RAR4 DOS times carry no time zone and are read as UTC.

A compressed file belongs to a decode *run*: a solid file continues the run of the file
before it, so reading it means decoding every file of the run before it. Nothing is decoded
while parsing. On first read (``container.run_extraction``) a run becomes two extractions
below the archive: ``<archive>#runN+K.packed`` (``Spliced``: the K data areas joined) and
its child ``<archive>#runN+K`` (``Derived``, codec ``rar-run``); a member is a ``Slice`` of
that output. Decoders: RAR5 (``codecs/rar/rar5.py``) and RAR 2.9/3.x with unpack version 29 or 36
(``codecs/rar/rar3.py``, PPMd in ``codecs/rar/ppmd7.py``). Not decoded: RAR 1.5/2.0/2.6 (unpack version
15/20/26), RAR 7 files with a dictionary over 4 GiB or version-1 algorithm, RAR3 Itanium and
custom VM filters, a filter inside a PPMd block, files of unknown size, encrypted files.
A status of ``ok`` on a compressed member says that a decoder exists for it; damage in the
packed data shows when it is read (``UnsupportedFormatException``, or a CRC mismatch).

Multi-volume sets (``volumes.py``): every volume is a whole archive and is parsed on its own.
On a group extraction (first volume = anchor, later volumes = members ``vol2``, ``vol3``, ...)
the root also has ``"volume_roots": [Node]``, the roots of the later volumes, and
``"missing_volumes"``. ``volumes.join`` builds the logical files (pieces of split files put
together); the view and the container use it.

Options: ``max_sfx`` (how far the signature is searched for behind a self-extractor stub,
default 1 MiB); ``missing_volumes`` (volume numbers known to be absent from a set);
``dict_max`` (largest decoder window or PPMd model that may be allocated, default 256 MiB:
a run that asks for more fails when it is read); ``recover`` (default false) and
``recover_max`` (default 64 MiB), below.

A header that fails its CRC or cannot be decoded ends the parse with
``UnsupportedFormatException``; the entries before it stay. With ``recover=True`` the walker
instead searches the next ``recover_max`` bytes for a file, service or end header whose CRC
holds and that is itself followed by a valid header (or by the end of the data), goes on
from there, and adds ``{"offset", "skipped", "reason"}`` to ``root["recovered"]``: the
damaged header's position and the bytes passed over (that header, its data, and anything
else up to the header found). It is off by default because it is a guess: the RAR4 header
CRC has 16 bits, and member data may itself hold an archive whose headers would be found.
The file of the damaged header is lost from the listing, and a solid run that continues
past the gap decodes to wrong data (its CRC check fails).
"""

from __future__ import annotations

import re
from typing import Any, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rar import meta
from thirdparty.pparse.lazy.rar.container import RarContainer
from thirdparty.pparse.lazy.rar.state import RarParsingSignature, RarParsingState, find_signature
from thirdparty.pparse.lazy.rar.volumes import claim
from thirdparty.pparse.codecs.rar.rar5 import DICT_MAX
from thirdparty.pparse.lib.identify import LoadPolicy, Match, ParserInfo, ProbeInput, Rank

_VOLUME_NAME = re.compile(r"\.(rar|[r-z]\d\d)$", re.IGNORECASE)


@pparse.parser_factory("thirdparty.pparse.lazy.rar")
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    max_sfx_opt = int(kwargs.get("max_sfx", meta.MAX_SFX))
    missing_opt = [int(n) for n in kwargs.get("missing_volumes", [])]
    dict_max_opt = int(kwargs.get("dict_max", DICT_MAX))
    recover_opt = bool(kwargs.get("recover", False))
    recover_max_opt = int(kwargs.get("recover_max", meta.RECOVER_MAX))

    class Parser(pparse.Parser):
        max_sfx = max_sfx_opt
        missing_volumes = missing_opt
        dict_max = dict_max_opt
        recover = recover_opt
        recover_max = recover_max_opt


        @staticmethod
        def match_extension(fname: str) -> bool:
            return bool(fname) and _VOLUME_NAME.search(fname) is not None


        @staticmethod
        def match_magic(cursor: pparse.Cursor) -> bool:
            return bytes(cursor.peek(len(meta.SIG_COMMON))) == meta.SIG_COMMON


        def make_root_node(
            self, parent: Optional[pparse.Node] = None, init_state: Type[RarParsingState] = RarParsingSignature
        ) -> pparse.Node:
            init_state = self._init_state_as_cls(init_state)
            root = pparse.Node(self._source.open(), self, default_value={}, parent=parent)
            root.ctx()._next_state(init_state)
            return root


        def __init__(self, source: pparse.Extraction, id: str = "rar") -> None:
            super().__init__(source, id, RarParsingState)


        @staticmethod
        def from_reader(reader: pparse.Reader, parent: Optional[Any] = None, name: str = "data.rar") -> pparse.Parser:
            """Create a parser over ``reader``; with ``parent`` the extraction is linked as a child."""
            return Parser(pparse.BytesExtraction.for_reader(name, reader, parent=parent))

    return Parser


def probe(sample: ProbeInput) -> Optional[Match]:
    """rar: a signature and a first header with a valid CRC (STRUCTURE); a signature alone, or behind a stub (MAGIC)."""
    head = bytes(sample.head)
    found = find_signature(head)
    if found is None:
        return None
    offset, generation = found
    label = "RAR5 archive" if generation == 5 else "RAR archive"
    if offset:
        return Match(Rank.MAGIC, f"rar signature at offset {offset} (self-extractor)", label)
    rest = head[len(meta.SIG5 if generation == 5 else meta.SIG4) :]
    try:
        if generation == 5:
            frame = meta.frame5(rest[:7])
            if frame is not None and len(rest) >= frame[2] + frame[1] and meta.crc5_ok(rest[: frame[2] + frame[1]]):
                return Match(Rank.STRUCTURE, "rar5 signature and a header with a valid CRC", label)
        else:
            frame4 = meta.frame4(rest[: meta.FRAME4])
            if frame4 is not None and len(rest) >= frame4[3] and meta.crc4_ok(rest[: frame4[3]]):
                return Match(Rank.STRUCTURE, "rar signature and a main header with a valid CRC", label)
    except pparse.UnsupportedFormatException:
        return None
    return Match(Rank.MAGIC, "rar signature", label)


INFO = ParserInfo(
    "thirdparty.pparse.lazy.rar",
    probe=probe,
    label="RAR archive",
    default_load=LoadPolicy("lazy"),
    partial_ok=False,
    container=RarContainer(),
    claim=claim,
)


def register(registry: pparse.TypeRegistry) -> None:
    """Register the rar parser and its classes with ``registry``."""
    registry.register_parser("thirdparty.pparse.lazy.rar", configure_pparser, INFO)
    registry.register_type(RarParsingState)
