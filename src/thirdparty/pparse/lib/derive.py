"""Helpers for parsers whose payload is a codec's output over the whole input (gzip, bzip2, ...)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from .data import DerivedData
from .extraction import BytesExtraction, Extraction
from .provenance import Derived
from .reader import Range


def source_window(extraction: Extraction) -> Tuple[Any, int, Optional[int]]:
    """``(data, start, size)`` of an extraction's bytes; ``size`` is ``None`` while unknown."""
    reader = extraction.open()
    start = reader.start() if isinstance(reader, Range) else reader.tell()
    if isinstance(reader, Range):
        size = reader.final_length()
    else:
        total = extraction.data().length
        size = None if total is None else total - start
    return extraction.data(), start, size


class SourceWindow:
    """Reads at absolute offsets of an extraction's ``Data``, kept inside the extraction's bytes.

    An extraction nested in another (a tar member, a 7z Copy stream, a decoded payload) shares
    its parent's ``Data``; a parser reading at absolute offsets must not run into the bytes
    after it (a sibling member, the outer archive's padding).

    The end is looked up again on every call: an open-ended window over a pending ``Data``
    learns its end when that data does.
    """


    def __init__(self, extraction: Extraction) -> None:
        self.extraction = extraction
        self.data, self.start, _size = source_window(extraction)


    def end(self) -> Optional[int]:
        """Absolute end offset of the window, or ``None`` while it is not known."""
        _data, start, size = source_window(self.extraction)
        return None if size is None else start + size


    def read(self, offset: int, n: int) -> bytes:
        """Up to ``n`` bytes at absolute ``offset``, never past the window's end."""
        end = self.end()
        if end is not None:
            n = min(n, end - offset)
        if n <= 0:
            return b""
        return bytes(self.data.open(offset).peek(n))


    def ends_at(self, offset: int) -> bool:
        """Whether the window is known to end at or before ``offset`` (no more bytes will come)."""
        end = self.end()
        return end is not None and offset >= end


    def remaining(self, offset: int) -> Optional[int]:
        """Bytes from ``offset`` to the window's end, or ``None`` while the end is not known."""
        end = self.end()
        return None if end is None else max(0, end - offset)


    def bound(self, offset: int, length: int) -> int:
        """``length`` cut to the window when the window ends before its ``Data`` does.

        A member that runs past its container's window is truncated there. A window that
        reaches the end of the available data is left alone: a cut file may grow, and short
        reads already show the cut.
        """
        end = self.end()
        total = getattr(self.data, "length", None)
        if end is None or (total is not None and end >= total):
            return length
        return max(0, min(length, end - offset))


def derive_payload(extraction: Extraction, name: str, codec: str) -> BytesExtraction:
    """Create the payload decoded by ``codec`` as a child of ``extraction`` (reusing an existing one).

    It is ``Derived`` data over the whole extraction with an open-ended length: bytes are
    decoded when read, and the length becomes known when the stream ends. While the
    extraction's own size is pending (a payload of a payload), the input runs to the end of
    its ``Data``, wherever that turns out to be.
    """
    for child in extraction.children():
        if child.name() == name and getattr(child.provenance(), "recipe", None) == codec:
            return child
    data, start, size = source_window(extraction)
    derived = DerivedData(data, codec, start, size, None)
    return BytesExtraction.child_of(
        extraction, name, Range.open_ended(derived.open()), provenance=Derived(extraction, codec, start, size)
    )


def derive_field(
    extraction: Extraction,
    codec: str,
    input: Any,
    length: Optional[int] = None,
    name: Optional[str] = None,
) -> BytesExtraction:
    """A compressed field's decoded bytes as a child extraction (PLAN-checkpoints-3-paths §5).

    Args:
        extraction: The extraction the field is in.
        codec: Codec name (``"zlib"``, ``"gzip"``, ``"deflate-raw"``, ...).
        input: The field's bytes: a ``Range`` over ``extraction``'s data, a list of
            ``(offset, length)`` pieces of it (finalized), or a ``SplicedData`` over it
            that the caller may still ``add`` pieces to (reads past the known pieces
            raise ``EndOfDataException`` until more are added or it is finalized).
        length: Decoded length, if the format records it.
        name: Child name (default: ``<extraction>@<hex offset>.<codec>``).

    Returns:
        The derived child (``Derived`` provenance; over a ``Spliced`` input
        extraction when the input is in pieces). The usual probe and parse
        machinery applies to it, at any depth.
    """
    from .data import SplicedData
    from .provenance import Spliced

    data = extraction.data()
    if isinstance(input, Range):
        if input.data() is not data:
            raise ValueError("a field's Range must be over the extraction's own data")
        start, size = input.start(), input.final_length()
        name = name or f"{extraction.name()}@{start:x}.{codec}"
        parent = extraction
        derived = DerivedData(data, codec, start, size, length)
        provenance = Derived(extraction, codec, start, size)
    else:
        if isinstance(input, SplicedData):
            spliced = input
            if spliced.source is not data:
                raise ValueError("a field's pieces must be in the extraction's own data")
        else:
            spliced = SplicedData(data, [(SplicedData.DATA, off, n) for off, n in input], complete=True)
        first = next((off for kind, off, _n in spliced.pieces if kind == SplicedData.DATA), 0)
        name = name or f"{extraction.name()}@{first:x}.{codec}"
        reader = Range(spliced.open(), spliced.length) if spliced.complete else Range.open_ended(spliced.open())
        parent = BytesExtraction(name=f"{name}.input", reader=reader, provenance=Spliced(extraction))
        extraction.add_child(parent)
        size = spliced.length if spliced.complete else None
        derived = DerivedData(spliced, codec, 0, size, length)
        provenance = Derived(parent, codec, 0, size)
    reader = Range(derived.open(), length) if length is not None else Range.open_ended(derived.open())
    return BytesExtraction.child_of(parent, name, reader, provenance=provenance)


UNSUPPORTED_MAGIC = {b"\x28\xb5\x2f\xfd": "zstd"}  # recognised, but no stdlib engine on Python < 3.14


def sniff_codec(head: bytes, confirm: int = 1024) -> Optional[str]:
    """The codec a byte field starts with (PLAN-checkpoints-3-paths §5), confirmed by decoding.

    Magic: gzip ``1f 8b 08``, zlib (``78`` with a valid header check), bzip2 ``BZh1-9`` then the
    block magic ``1AY&SY``, xz ``FD 37 7A 58 5A 00``, lz4 ``04 22 4D 18`` (frame descriptor and header checksum checked by decoding). A hit counts only when ``head`` (up to
    64 KiB of the field) decodes to at least ``confirm`` bytes, or to its end, without error;
    zlib's two-byte header alone is weak. bzip2, xz and lz4 have long magic and emit nothing
    before a whole block, so for them decoding without error is enough. Recognised codecs without an engine (zstd) are
    returned by name, unconfirmed.

    Returns:
        A codec name, or ``None``.
    """
    from .codecs import codec as get_codec

    for magic, name in UNSUPPORTED_MAGIC.items():
        if head.startswith(magic):
            return name
    if head[:3] == b"\x1f\x8b\x08":
        name = "gzip"
    elif len(head) >= 2 and head[0] == 0x78 and (head[0] << 8 | head[1]) % 31 == 0 and not head[1] & 0x20:
        name = "zlib"
    elif head[:3] == b"BZh" and len(head) >= 10 and 0x31 <= head[3] <= 0x39 and head[4:10] == b"1AY&SY":
        name = "bzip2"
    elif head[:6] == b"\xfd7zXZ\x00":
        name = "xz"
    elif head[:4] == b"\x04\x22\x4d\x18":
        name = "lz4"
    else:
        return None
    try:
        dec = get_codec(name).new_decoder()
        out = dec.decompress(bytes(head[: 64 * 1024]), confirm)
    except Exception:  # noqa: BLE001 (any decoder complaint means "not this codec")
        return None
    if name in ("bzip2", "xz", "lz4"):
        return name  # long magic, and no output before a whole block: decoding without error is enough
    return name if len(out) >= confirm or getattr(dec, "eof", False) else None
