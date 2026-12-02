"""bzip2 as a container: exactly one entry, the decompressed payload (PLAN-bzip2 §9)."""

from __future__ import annotations

import bz2
from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.bzip2 import meta
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.bzip2"
SAMPLE_INPUT = 1 << 20  # one block compresses to at most about 900 KiB


class Bzip2Container(Container):
    """One entry: the decompressed payload (size unknown until the stream is read)."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        win = SourceWindow(extraction)
        if not meta.looks_like_header(win.read(win.start, meta.HEADER_LEN)):
            raise pparse.UnsupportedFormatException("not a bzip2 stream")
        name = meta.payload_name(extraction.name())
        yield EntryDesc(name, f"{extraction.name()}/{name}", None, False, name)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Decode only the first block(s): at most ``head`` bytes of output."""
        win = SourceWindow(extraction)
        raw = win.read(win.start, SAMPLE_INPUT)
        try:
            out = bz2.BZ2Decompressor().decompress(raw, head)
        except (OSError, EOFError, ValueError):
            out = b""  # probes then see no bytes
        return ProbeInput(entry.name, entry.path, None, out[:head], b"", MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        return derive_payload(extraction, entry.key, "bzip2").open().peek(max_bytes)


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return derive_payload(extraction, entry.key, "bzip2")
