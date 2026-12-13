"""An LZ4 frame file as a container: exactly one entry, the decompressed payload (TASK-18.15)."""

from __future__ import annotations

from typing import Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.codecs.lz4 import Lz4FrameDecoder
from thirdparty.pparse.lazy.lz4 import meta
from thirdparty.pparse.lib.container import Container, EntryDesc
from thirdparty.pparse.lib.derive import SourceWindow, derive_payload
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.lz4"
SAMPLE_INPUT = (4 << 20) + 64  # one maximum-size block and its header


def check_start(head: bytes) -> None:
    """Raise ``UnsupportedFormatException`` unless ``head`` starts with an LZ4 frame this codec reads."""
    kind, at = meta.first_frame(head)
    if kind == "legacy":
        raise pparse.UnsupportedFormatException("lz4 legacy frame format is not supported")
    if kind != "frame" or meta.descriptor(head, at + 4) is None:
        raise pparse.UnsupportedFormatException("not an lz4 frame")


class Lz4Container(Container):
    """One entry: the decompressed payload (size unknown until the frames are read)."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        win = SourceWindow(extraction)
        check_start(win.read(win.start, PROBE_HEAD))
        name = meta.payload_name(extraction.name())
        yield EntryDesc(name, f"{extraction.name()}/{name}", None, False, name)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Decode only the start: at most ``head`` bytes of output."""
        win = SourceWindow(extraction)
        raw = win.read(win.start, SAMPLE_INPUT)
        try:
            out = Lz4FrameDecoder().decompress(raw, head)
        except (pparse.UnsupportedFormatException, pparse.EndOfDataException):
            out = b""  # probes then see no bytes
        return ProbeInput(entry.name, entry.path, None, out[:head], b"", MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        return derive_payload(extraction, entry.key, "lz4").open().peek(max_bytes)


    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.Extraction:
        return derive_payload(extraction, entry.key, "lz4")
