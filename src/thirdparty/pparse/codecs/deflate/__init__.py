"""The DEFLATE family: ``deflate-raw`` (alias ``zip-inflate``), ``zlib`` and ``gzip``.

``walk.py`` finds block boundaries for decoder checkpoints (``lib/checkpoints.py``).
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, List, Optional, Tuple

from thirdparty.pparse.lib.codecs import (
    Codec,
    MemberDecoder,
    all_zero,
    decode_member,
)
from thirdparty.pparse.lib.exceptions import EndOfDataException, UnsupportedFormatException

GZIP_FIXED_HEADER = 10
_FHCRC, _FEXTRA, _FNAME, _FCOMMENT = 0x02, 0x04, 0x08, 0x10
_RESERVED = 0xE0


def gzip_header_length(buf: bytes, pos: int = 0) -> int:
    """Return the length of the gzip member header starting at ``buf[pos]``.

    Raises:
        EndOfDataException: If ``buf`` ends inside the header.
        UnsupportedFormatException: If it is not a gzip header.
    """
    if len(buf) - pos < GZIP_FIXED_HEADER:
        raise EndOfDataException("Not enough data to parse gzip header", offset=pos)
    if buf[pos : pos + 3] != b"\x1f\x8b\x08":
        raise UnsupportedFormatException(f"bad gzip magic {bytes(buf[pos : pos + 3])!r}", offset=pos)
    flags = buf[pos + 3]
    if flags & _RESERVED:
        raise UnsupportedFormatException(f"reserved gzip flag bits set ({flags:#x})", offset=pos)
    p = pos + GZIP_FIXED_HEADER
    if flags & _FEXTRA:
        if len(buf) - p < 2:
            raise EndOfDataException("Not enough data to parse gzip extra length", offset=p)
        p += 2 + struct.unpack_from("<H", buf, p)[0]
    for flag in (_FNAME, _FCOMMENT):
        if flags & flag:
            end = _find_nul(buf, p)
            if end < 0:
                raise EndOfDataException("Not enough data to parse gzip name/comment", offset=p)
            p = end + 1
    if flags & _FHCRC:
        p += 2
    if p > len(buf):
        raise EndOfDataException("Not enough data to parse gzip header", offset=pos)
    return p - pos


def _find_nul(buf: Any, pos: int) -> int:
    """Return the index of the first NUL at or after ``pos`` in any bytes-like ``buf``, or -1."""
    if hasattr(buf, "find"):
        return buf.find(b"\0", pos)
    view = memoryview(buf)
    step = 4096
    for start in range(pos, len(view), step):
        i = bytes(view[start : start + step]).find(b"\0")
        if i >= 0:
            return start + i
    return -1


class GzipDecoder(MemberDecoder):
    """Streaming decoder of one or more concatenated gzip members.

    Each member's header is parsed, its body inflated and its CRC-32/ISIZE
    trailer checked. Supports ``copy()``.
    """

    MAGIC = b"\x1f\x8b"


    def __init__(self) -> None:
        super().__init__()
        self._dec: Any = None  # raw inflater while inside a member body
        self._trailer = False
        self._crc: Optional[int] = 0  # None: resumed mid-member, the CRC so far is unknown
        self._size = 0
        # Member headers seen by the last ``decompress`` calls, as ``(member index, bytes from the
        # header to the end of the input given, output produced in that call before it)``; the
        # caller drains it.
        self.member_starts: List[Tuple[int, int, int]] = []


    @classmethod
    def restored(cls, inflater: Any, members: int, size: int, trailer: Any = None) -> GzipDecoder:
        """A decoder resumed inside member ``members`` (0-based), ``size`` output bytes into it.

        ``inflater`` continues the member's DEFLATE data (``checkpoints.RestoredInflater``).
        ``trailer()`` returns the source byte where the member's trailer starts, if known;
        it is needed when the inflater's input was bit-shifted. The CRC of the part before
        the checkpoint is unknown, so the trailer's ISIZE is checked but its CRC is not.
        """
        dec = cls()
        dec._dec = inflater
        dec._members = members
        dec._crc = None
        dec._size = size
        dec._trailer_at = trailer
        return dec


    def _rest(self) -> bytes:
        """The input after the member's DEFLATE data, in source bytes."""
        dec = self._dec
        if getattr(dec, "exact", True):
            return dec.unused_data
        from thirdparty.pparse.lib.checkpoints import CheckpointError

        at = self._trailer_at() if getattr(self, "_trailer_at", None) else None
        rest = dec.remainder_from(at) if at is not None else None
        if rest is None:
            raise CheckpointError("gzip member end after a bit-shifted restore is not known")
        return rest


    def _between_members(self) -> bool:
        return self._dec is None and not self._trailer


    @property
    def needs_input(self) -> bool:
        return not self.unconsumed_tail and getattr(self._dec, "needs_input", True)


    def end_input(self) -> bytes:
        """The input has ended: flush a restored inflater's held-back byte (no-op otherwise)."""
        flush = getattr(self._dec, "end_input", None)
        return b"" if flush is None else self._after(flush())


    def _after(self, chunk: bytes) -> bytes:
        if self._crc is not None:
            self._crc = zlib.crc32(chunk, self._crc)
        self._size += len(chunk)
        if self._dec is not None and self._dec.eof:
            rest = self._rest()
            self._dec, self._trailer = None, True
            return chunk + self.decompress(rest)
        return chunk


    def copy(self) -> GzipDecoder:
        other = GzipDecoder.__new__(GzipDecoder)
        other.__dict__.update(self.__dict__)
        other.member_starts = list(self.member_starts)
        if self._dec is not None:
            other._dec = self._dec.copy()
        return other


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        out = []
        produced = 0
        data = bytes(data)
        self.unconsumed_tail = b""
        while True:
            if self._dec is not None:
                limit = max_length - produced if max_length else 0
                if max_length and limit <= 0:
                    self.unconsumed_tail = data
                    break
                try:
                    chunk = self._dec.decompress(data, limit)
                except zlib.error as e:
                    raise UnsupportedFormatException(f"corrupt gzip data ({e})") from None
                if self._crc is not None:
                    self._crc = zlib.crc32(chunk, self._crc)
                self._size += len(chunk)
                out.append(chunk)
                produced += len(chunk)
                if not self._dec.eof:
                    self.unconsumed_tail = self._dec.unconsumed_tail
                    break
                data = self._rest()
                self._dec = None
                self._trailer = True
                continue
            buf = self._head + data
            self._head = data = b""
            if self._trailer:
                if len(buf) < 8:
                    self._head = buf
                    break
                crc, isize = struct.unpack_from("<II", buf, 0)
                crc_bad = self._crc is not None and crc != self._crc & 0xFFFFFFFF
                if crc_bad or isize != self._size & 0xFFFFFFFF:
                    raise UnsupportedFormatException("gzip member crc32/isize mismatch")
                self._trailer = False
                self._members += 1
                data = buf[8:]
                continue
            started = self._start_member(buf)
            if started is None:
                break
            try:
                n = gzip_header_length(started)
            except EndOfDataException:
                self._head = started
                break
            self.member_starts.append((self._members, len(started), produced))
            self._dec = zlib.decompressobj(-zlib.MAX_WBITS)
            self._crc = self._size = 0
            data = started[n:]
        return b"".join(out)


class DeflateRawCodec(Codec):
    name = "deflate-raw"
    aliases = ("zip-inflate",)
    resume_class = "small"
    streamable = True
    checkpointable = True


    def new_decoder(self) -> Any:
        return zlib.decompressobj(-zlib.MAX_WBITS)


    def decompress(self, raw: bytes) -> bytes:
        return decode_member(self.new_decoder(), memoryview(raw).cast("B"), 0, "deflate")[0]


class ZlibCodec(Codec):
    name = "zlib"
    resume_class = "small"
    streamable = True
    checkpointable = True


    def new_decoder(self) -> Any:
        return zlib.decompressobj()


    def decompress(self, raw: bytes) -> bytes:
        return decode_member(zlib.decompressobj(), memoryview(raw).cast("B"), 0, "zlib")[0]


class GzipCodec(Codec):
    name = "gzip"
    resume_class = "small"
    streamable = True
    checkpointable = True
    multi_member = True


    def new_decoder(self) -> Any:
        return GzipDecoder()


    def decompress(self, raw: bytes) -> bytes:
        view = memoryview(raw).cast("B")
        if not len(view):
            raise EndOfDataException("Not enough data to parse gzip header", offset=0)
        parts = []
        pos = 0
        while pos < len(view):
            if parts and view[pos] == 0 and all_zero(view[pos:]):
                break  # zero padding after the last member
            start = pos + gzip_header_length(view, pos)
            data, trailer = decode_member(zlib.decompressobj(-zlib.MAX_WBITS), view, start, "gzip")
            if len(view) - trailer < 8:
                raise EndOfDataException("Not enough data to parse gzip trailer", offset=trailer)
            crc, isize = struct.unpack_from("<II", view, trailer)
            if crc != zlib.crc32(data) & 0xFFFFFFFF or isize != len(data) & 0xFFFFFFFF:
                raise UnsupportedFormatException("gzip member crc32/isize mismatch", offset=trailer)
            parts.append(data)
            pos = trailer + 8
        return b"".join(parts)
