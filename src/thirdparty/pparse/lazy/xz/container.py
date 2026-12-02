"""xz / lzma as a container: exactly one entry, the decompressed payload (PLAN-xz §9)."""

from __future__ import annotations

import lzma
from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.xz import meta
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.xz"
SAMPLE_INPUT = 1 << 20


def _codec(head: bytes) -> str:
    return "xz" if head[:6] == meta.MAGIC else "lzma-alone"


class XzContainer(Container):
    """One entry: the decompressed payload (size unknown until read)."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        win = SourceWindow(extraction)
        head = win.read(win.start, 13)
        if head[:6] != meta.MAGIC and meta.alone_header(head) is None:
            raise pparse.UnsupportedFormatException("not an xz or lzma stream")
        name = meta.payload_name(extraction.name())
        yield EntryDesc(name, f"{extraction.name()}/{name}", None, False, name)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Decode only the start: at most ``head`` bytes of output."""
        win = SourceWindow(extraction)
        raw = win.read(win.start, SAMPLE_INPUT)
        fmt = lzma.FORMAT_XZ if raw[:6] == meta.MAGIC else lzma.FORMAT_ALONE
        try:
            out = lzma.LZMADecompressor(fmt).decompress(raw, head)
        except lzma.LZMAError:
            out = b""  # probes then see no bytes
        return ProbeInput(entry.name, entry.path, None, out[:head], b"", MODULE)


    def _payload(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        win = SourceWindow(extraction)
        return derive_payload(extraction, entry.key, _codec(win.read(win.start, 6)))


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        return self._payload(extraction, entry).open().peek(max_bytes)


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return self._payload(extraction, entry)
