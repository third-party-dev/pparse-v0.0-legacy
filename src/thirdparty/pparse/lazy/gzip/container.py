"""gzip as a container: exactly one entry, the decompressed payload (PLAN-gzip §8)."""

from __future__ import annotations

import struct
import zlib
from typing import Iterator, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gzip import meta
from thirdparty.pparse.codecs.deflate import gzip_header_length
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.derive import derive_payload as _derive
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.gzip"
SAMPLE_INFLATE = 64 * 1024
HEAD_MAX = 1 << 17  # FEXTRA (up to 64 KiB) plus a generous FNAME


def derive_payload(extraction: pparse.Extraction, name: str) -> pparse.BytesExtraction:
    """The gzip payload as a child of ``extraction`` (see ``lib.derive.derive_payload``)."""
    return _derive(extraction, name, "gzip")


def head_name(head: bytes, archive_name: str) -> str:
    """Payload name from the first member's header bytes (FNAME if it is in ``head``)."""
    fname = None
    try:
        if head[3] & meta.FNAME:
            pos = meta.FIXED_LEN
            if head[3] & meta.FEXTRA:
                pos += 2 + struct.unpack_from("<H", head, pos)[0]
            end = head.find(b"\0", pos)
            if end > pos:
                fname = head[pos:end].decode("latin-1")
    except (struct.error, IndexError):
        pass
    return meta.payload_name(archive_name, fname)


class GzipContainer(Container):
    """One entry: the decompressed payload."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        win = SourceWindow(extraction)
        head = win.read(win.start, 512)
        if not meta.looks_like_header(head):
            raise pparse.UnsupportedFormatException("not a gzip member header")
        if head[3] & meta.FNAME and len(head) == 512 and head.find(b"\0", meta.FIXED_LEN) < 0:
            head = win.read(win.start, HEAD_MAX)  # the name runs past 512 bytes: name it as the parser will
        name = head_name(head, extraction.name())
        yield EntryDesc(name, f"{extraction.name()}/{name}", self._size_hint(win), False, name)


    @staticmethod
    def _size_hint(win: SourceWindow) -> Optional[int]:
        """ISIZE of a (likely) single-member file under 4 GiB: a hint only; ``None`` if unsure."""
        size = win.remaining(win.start)
        if size is None or size < meta.FIXED_LEN + meta.TRAILER_LEN or size >= 1 << 32:
            return None
        tail = win.read(win.start + size - 4, 4)
        return struct.unpack("<I", tail)[0] if len(tail) == 4 else None


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Decompress only the head (at most 64 KiB); the tail is left empty."""
        win = SourceWindow(extraction)
        raw = win.read(win.start, SAMPLE_INFLATE * 4)
        out = b""
        try:
            dec = zlib.decompressobj(-zlib.MAX_WBITS)
            out = dec.decompress(raw[gzip_header_length(raw, 0) :], min(head, SAMPLE_INFLATE))
        except (pparse.EndOfDataException, pparse.UnsupportedFormatException, zlib.error):
            out = b""  # probes then see no bytes
        return ProbeInput(entry.name, entry.path, entry.size, out[:head], b"", MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        child = derive_payload(extraction, entry.key)
        reader = child.open()
        return reader.peek(max_bytes)


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return derive_payload(extraction, entry.key)

