"""Bit-aligned reading for formats whose blocks start mid-byte (DEFLATE, bzip2).

Streams such as DEFLATE and bzip2 put block boundaries at arbitrary *bit*
offsets. To resume decoding there, the input is shifted so the wanted bit becomes
bit 0 of the first byte. ``BitShifter`` does that chunk by chunk, and
``BitShiftReader`` reads a ``Data`` window through one
(PLAN-checkpoints-2-deflate §3). The shift uses ``int.from_bytes``, so it runs
at C speed per chunk.

Bits are numbered LSB-first within a byte, as DEFLATE reads them: dropping ``k``
bits means ``out[i] = (in[i] >> k) | (in[i + 1] << (8 - k))``. bzip2 is MSB-first;
use ``BitShifter(k, msb_first=True)``, which drops the first ``k`` bits from the
high end instead.
"""

from __future__ import annotations

from typing import Any, Optional


class BitShifter:
    """Drop the first ``skip`` bits of a byte stream, fed in chunks.

    Args:
        skip: Number of leading bits to drop (any non-negative int; whole bytes
            are dropped too).
        msb_first: Bit order within a byte. ``False`` (DEFLATE): bit 0 is the
            first bit. ``True`` (bzip2): bit 7 is the first bit.
    """


    def __init__(self, skip: int, msb_first: bool = False) -> None:
        if skip < 0:
            raise ValueError("skip must be >= 0")
        self.msb_first = msb_first
        self._drop_bytes, self._k = divmod(skip, 8)
        self._pending = b""


    def feed(self, chunk: bytes, final: bool = False) -> bytes:
        """Return the shifted bytes that are complete; with ``final`` also the partial tail.

        Without ``final`` one byte is held back, because its output needs the next
        input byte. The last output byte (``final=True``) holds the remaining
        ``8 - k`` bits, zero-padded.
        """
        if self._drop_bytes:
            drop = min(self._drop_bytes, len(chunk))
            chunk = chunk[drop:]
            self._drop_bytes -= drop
            if self._drop_bytes:
                return b""
        if self._k == 0:
            return bytes(chunk)
        buf = self._pending + bytes(chunk)
        if not buf:
            return b""
        n = len(buf)
        if self.msb_first:
            value = int.from_bytes(buf, "big") << self._k & ((1 << (8 * n)) - 1)
            out = value.to_bytes(n, "big")
        else:
            out = (int.from_bytes(buf, "little") >> self._k).to_bytes(n, "little")
        if final:
            self._pending = b""
            return out
        self._pending = buf[-1:]
        return out[: n - 1]


class BitShiftReader:
    """Read a ``Data`` window starting at a bit offset, as shifted bytes.

    Args:
        source: The ``Data`` to read.
        in_bit: Bit offset into ``source`` (absolute) where the stream starts.
        end: Absolute byte offset where the window ends (default: ``source.length``).
        msb_first: Bit order (see ``BitShifter``).
    """


    def __init__(self, source: Any, in_bit: int, end: Optional[int] = None, msb_first: bool = False) -> None:
        self.source = source
        self.end = source.length if end is None else end
        self._pos = in_bit // 8
        self._shifter = BitShifter(in_bit % 8, msb_first)
        self._done = False


    def read(self, size: int = 1 << 20) -> bytes:
        """Return up to about ``size`` shifted bytes (``b""`` at the end)."""
        while not self._done:
            n = min(size, self.end - self._pos)
            if n <= 0:
                self._done = True
                return self._shifter.feed(b"", final=True)
            chunk = self.source.open(self._pos).peek(n)
            self._pos += len(chunk)
            if len(chunk) < n or self._pos >= self.end:
                self._done = True
                return self._shifter.feed(chunk, final=True)
            out = self._shifter.feed(chunk)
            if out:
                return out
        return b""


    def read_all(self) -> bytes:
        """Return every remaining shifted byte."""
        parts = []
        while True:
            part = self.read()
            if not part:
                return b"".join(parts)
            parts.append(part)
