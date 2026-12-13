"""A bare zlib stream as a container: exactly one entry, the decompressed payload (TASK-18.13)."""

from __future__ import annotations

import zlib
from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zlib import meta
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.zlib"
SAMPLE_INPUT = 1 << 20


def check_header(head: bytes) -> None:
    """Raise ``UnsupportedFormatException`` unless ``head`` starts a zlib stream we can decode."""
    if not meta.looks_like_header(head):
        raise pparse.UnsupportedFormatException("not a zlib stream")
    if meta.needs_dictionary(head):
        raise pparse.UnsupportedFormatException("zlib stream needs a preset dictionary, which is not available")


class ZlibContainer(Container):
    """One entry: the decompressed payload (size unknown until the stream is read)."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        win = SourceWindow(extraction)
        check_header(win.read(win.start, meta.HEADER_LEN))
        name = meta.payload_name(extraction.name())
        yield EntryDesc(name, f"{extraction.name()}/{name}", None, False, name)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Decode only the start: at most ``head`` bytes of output."""
        win = SourceWindow(extraction)
        raw = win.read(win.start, SAMPLE_INPUT)
        try:
            out = zlib.decompressobj().decompress(raw, head)
        except zlib.error:
            out = b""  # probes then see no bytes
        return ProbeInput(entry.name, entry.path, None, out[:head], b"", MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        return derive_payload(extraction, entry.key, "zlib").open().peek(max_bytes)


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return derive_payload(extraction, entry.key, "zlib")
