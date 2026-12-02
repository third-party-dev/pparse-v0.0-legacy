"""Codecs: the allow-listed ways bytes are derived from other bytes.

A ``Codec`` turns a window of source bytes into derived bytes (inflate a zip
entry, gunzip a payload, ...). ``Derived`` provenance and ``DerivedData`` name a
codec; names read from XML only ever select codecs defined here, never code
(PLAN-checkpoints-1-codecs §2).

Names (``CODEC_NAMES``) are ``stored``, ``deflate-raw``, ``zlib``, ``gzip``,
``bzip2``, ``xz`` and ``lzma-alone``. ``zip-stored`` and ``zip-inflate`` are permanent aliases of
``stored`` and ``deflate-raw``, so older saved documents still load.

Every codec can decode a whole buffer (``decompress``). Codecs with
``streamable = True`` (all but ``stored``) also give a streaming decoder
(``new_decoder``) that ``DerivedData`` uses for bounded, windowed access to large
outputs and for outputs whose length is not known yet (PLAN-checkpoints-1 §5).
A decoder has zlib's ``decompressobj`` interface (``decompress(chunk,
max_length)``, ``unconsumed_tail``, ``eof``) plus ``needs_input``; it has
``copy()`` only when the codec is ``checkpointable``. For multi-member codecs
(gzip, bzip2) ``eof`` means "between members": more members may follow until
the input ends.

Errors: data that cannot be valid raises ``UnsupportedFormatException``;
data that ends too early raises ``EndOfDataException`` (more may come). A
buffer cut exactly between two members is itself a valid stream, so
``decompress`` cannot tell it was truncated; callers that know the source
length (``DerivedData``) check that they have all of it.

``resume_class`` is how the codec can resume midstream (PLAN-checkpoints §5.2):
``free``, ``small``, ``boundary`` or ``start``.
"""

from __future__ import annotations

import bz2
import lzma
import struct
import zlib
from typing import Any, Dict, List, Optional, Tuple

from .exceptions import EndOfDataException, UnsupportedFormatException

GZIP_FIXED_HEADER = 10
_FHCRC, _FEXTRA, _FNAME, _FCOMMENT = 0x02, 0x04, 0x08, 0x10
_RESERVED = 0xE0
_CHUNK = 1 << 20  # input fed to a decoder per call, so multi-member input is not re-copied


class UnknownCodecError(ValueError):
    """Raised for a codec name that is not in the allow-list."""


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


def _all_zero(view: memoryview) -> bool:
    """Return whether ``view`` holds only zero bytes, scanning it in bounded chunks."""
    return all(not bytes(view[i : i + _CHUNK]).strip(b"\0") for i in range(0, len(view), _CHUNK))


def _decode_member(dec: Any, view: memoryview, start: int, what: str) -> Tuple[bytes, int]:
    """Feed ``view[start:]`` to ``dec`` in chunks until its stream ends.

    Returns:
        ``(output, end)``: the decoded bytes and the offset just past the stream.

    Raises:
        EndOfDataException: If the input ends before the stream does.
        UnsupportedFormatException: If the decoder rejects the data.
    """
    parts = []
    p = start
    try:
        while not dec.eof and p < len(view):
            chunk = view[p : p + _CHUNK]
            parts.append(dec.decompress(chunk))
            p += len(chunk)
    except (zlib.error, OSError, EOFError) as e:
        raise UnsupportedFormatException(f"corrupt {what} data ({e})", offset=start) from None
    if not dec.eof:
        raise EndOfDataException(f"{what} stream ends early", offset=start)
    return b"".join(parts), p - len(dec.unused_data)


class _MemberDecoder:
    """Shared parts of the multi-member streaming decoders.

    ``_head`` holds input that has been fed but not decoded yet (a partial
    member header or trailer); ``_members`` counts finished members. After at
    least one member, zero bytes where a header would start are padding, and
    only zeros may follow.
    """

    MAGIC = b""


    def __init__(self) -> None:
        self._head = b""
        self._members = 0
        self._padding = False
        self.unconsumed_tail = b""


    def _between_members(self) -> bool:
        raise NotImplementedError


    @property
    def eof(self) -> bool:
        """Whether the input so far ends exactly between members (after at least one)."""
        return self._members > 0 and self._between_members() and not self._head


    def _start_member(self, buf: bytes) -> Optional[bytes]:
        """Handle input at a member boundary: padding, or the start of the next member.

        Returns:
            ``None`` when nothing more can be done with ``buf`` yet, else ``buf``.
        """
        if not buf:
            return None
        if self._members and (self._padding or buf[0] == 0):
            if buf.strip(b"\0"):
                raise UnsupportedFormatException(f"data after {self.MAGIC!r} stream padding")
            self._padding = True
            return None
        return buf


class GzipDecoder(_MemberDecoder):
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
        from .checkpoints import CheckpointError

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


class _FramedDecoder(_MemberDecoder):
    """Streaming decoder of one or more concatenated streams of a ``bz2``/``lzma`` style decompressor.

    Subclasses set ``FACTORY`` (makes a decompressor), ``ERRORS`` (its corrupt-data exceptions)
    and ``NAME``. No ``copy()``: these engines cannot be duplicated.
    """

    FACTORY: Any = None
    ERRORS: Tuple[type, ...] = ()
    NAME = ""
    SKIP_ZEROS = False  # zero padding between streams (xz), instead of only after the last one


    def __init__(self) -> None:
        super().__init__()
        self._dec: Any = None


    def _between_members(self) -> bool:
        return self._dec is None


    @property
    def needs_input(self) -> bool:
        return not self.unconsumed_tail and (self._dec is None or self._dec.needs_input)


    def _start_member(self, buf: bytes) -> Optional[bytes]:
        if not self.SKIP_ZEROS:
            return super()._start_member(buf)
        if self._members:
            buf = buf.lstrip(b"\0")
        return buf or None


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        out = []
        produced = 0
        data = bytes(data)
        self.unconsumed_tail = b""
        while True:
            if self._dec is None:
                buf = self._start_member(self._head + data)
                self._head = data = b""
                if buf is None:
                    break
                self._dec = self.FACTORY()
                data = buf
            limit = max_length - produced if max_length else -1
            if max_length and limit <= 0:
                self.unconsumed_tail = data
                break
            try:
                chunk = self._dec.decompress(data, limit)
            except self.ERRORS as e:
                raise UnsupportedFormatException(f"corrupt {self.NAME} data ({e})") from None
            out.append(chunk)
            produced += len(chunk)
            if not self._dec.eof:
                break
            data = self._dec.unused_data
            self._dec = None
            self._members += 1
            if not self.MULTI:
                break
        return b"".join(out)


    MULTI = True


class Bzip2Decoder(_FramedDecoder):
    """Streaming decoder of one or more concatenated bzip2 streams."""

    MAGIC = b"BZh"
    FACTORY = staticmethod(bz2.BZ2Decompressor)
    ERRORS = (OSError, EOFError)
    NAME = "bzip2"


class XzDecoder(_FramedDecoder):
    """Streaming decoder of concatenated xz streams (zero stream padding between them is skipped)."""

    MAGIC = b"\xfd7zXZ"
    FACTORY = staticmethod(lambda: lzma.LZMADecompressor(lzma.FORMAT_XZ))
    ERRORS = (lzma.LZMAError,)
    NAME = "xz"
    SKIP_ZEROS = True


class LzmaAloneDecoder(_FramedDecoder):
    """Streaming decoder of one legacy ``.lzma`` (LZMA_Alone) stream."""

    MAGIC = b""
    FACTORY = staticmethod(lambda: lzma.LZMADecompressor(lzma.FORMAT_ALONE))
    ERRORS = (lzma.LZMAError,)
    NAME = "lzma-alone"
    MULTI = False


class Codec:
    """Base class of codecs.

    Attributes:
        name: Canonical name.
        aliases: Other accepted names.
        resume_class: ``free``, ``small``, ``boundary`` or ``start``.
        streamable: Whether ``new_decoder`` is supported.
        checkpointable: Whether its decoders support ``copy()`` (in-session
            midstream checkpoints).
        multi_member: Whether a stream may continue after its decoder reports
            ``eof`` (concatenated members), so only the end of input ends it.
    """

    name = ""
    aliases: Tuple[str, ...] = ()
    resume_class = "start"
    streamable = False
    checkpointable = False
    multi_member = False
    parametric = False  # needs parameters (``DerivedData.params``): ``new_decoder(params)``, ``decompress(raw, params)``


    def decompress(self, raw: bytes) -> bytes:
        """Return the derived bytes of the complete source ``raw``."""
        raise NotImplementedError


    def new_decoder(self) -> Any:
        """Return a streaming decoder (see the module docstring)."""
        raise UnsupportedFormatException(f"codec {self.name!r} has no streaming decoder")


class StoredCodec(Codec):
    name = "stored"
    aliases = ("zip-stored",)
    resume_class = "free"


    def decompress(self, raw: bytes) -> bytes:
        return bytes(raw)


class DeflateRawCodec(Codec):
    name = "deflate-raw"
    aliases = ("zip-inflate",)
    resume_class = "small"
    streamable = True
    checkpointable = True


    def new_decoder(self) -> Any:
        return zlib.decompressobj(-zlib.MAX_WBITS)


    def decompress(self, raw: bytes) -> bytes:
        return _decode_member(self.new_decoder(), memoryview(raw).cast("B"), 0, "deflate")[0]


class ZlibCodec(Codec):
    name = "zlib"
    resume_class = "small"
    streamable = True
    checkpointable = True


    def new_decoder(self) -> Any:
        return zlib.decompressobj()


    def decompress(self, raw: bytes) -> bytes:
        return _decode_member(zlib.decompressobj(), memoryview(raw).cast("B"), 0, "zlib")[0]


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
            if parts and view[pos] == 0 and _all_zero(view[pos:]):
                break  # zero padding after the last member
            start = pos + gzip_header_length(view, pos)
            data, trailer = _decode_member(zlib.decompressobj(-zlib.MAX_WBITS), view, start, "gzip")
            if len(view) - trailer < 8:
                raise EndOfDataException("Not enough data to parse gzip trailer", offset=trailer)
            crc, isize = struct.unpack_from("<II", view, trailer)
            if crc != zlib.crc32(data) & 0xFFFFFFFF or isize != len(data) & 0xFFFFFFFF:
                raise UnsupportedFormatException("gzip member crc32/isize mismatch", offset=trailer)
            parts.append(data)
            pos = trailer + 8
        return b"".join(parts)


class Bzip2Codec(Codec):
    name = "bzip2"
    resume_class = "boundary"
    streamable = True
    multi_member = True


    def new_block_decoder(self) -> Any:
        """A decoder that reports its block starts (persistent checkpoints, ``lib.blockdec``)."""
        from .blockdec import Bzip2BlockDecoder

        return Bzip2BlockDecoder()


    def new_decoder(self) -> Any:
        return Bzip2Decoder()


    def decompress(self, raw: bytes) -> bytes:
        view = memoryview(raw).cast("B")
        if not len(view):
            raise EndOfDataException("Not enough data to parse bzip2 header", offset=0)
        parts = []
        pos = 0
        while pos < len(view):
            if parts and view[pos] == 0 and _all_zero(view[pos:]):
                break  # zero padding after the last stream
            data, pos = _decode_member(bz2.BZ2Decompressor(), view, pos, "bzip2")
            parts.append(data)
        return b"".join(parts)


class XzCodec(Codec):
    name = "xz"
    resume_class = "boundary"
    streamable = True
    multi_member = True


    def new_block_decoder(self) -> Any:
        """A decoder that reports its block starts (persistent checkpoints, ``lib.blockdec``)."""
        from .blockdec import XzBlockDecoder

        return XzBlockDecoder()


    def new_decoder(self) -> Any:
        return XzDecoder()


    def decompress(self, raw: bytes) -> bytes:
        return _decode_whole(XzDecoder(), raw, "xz")


class LzmaAloneCodec(Codec):
    name = "lzma-alone"
    resume_class = "start"
    streamable = True


    def new_decoder(self) -> Any:
        return LzmaAloneDecoder()


    def decompress(self, raw: bytes) -> bytes:
        return _decode_whole(LzmaAloneDecoder(), raw, "lzma-alone")


class SizedDecoder:
    """A decoder that stops after ``size`` bytes of output (7z LZMA1 has no end marker).

    Wraps an ``lzma``/``zlib``/codec decoder; ``eof`` once ``size`` bytes are out (or the
    inner decoder ends).
    """


    def __init__(self, dec: Any, size: int) -> None:
        self._dec = dec
        self._size = size
        self._out = 0


    @property
    def eof(self) -> bool:
        return self._out >= self._size or bool(getattr(self._dec, "eof", False))


    @property
    def unused_data(self) -> bytes:
        return getattr(self._dec, "unused_data", b"")


    @property
    def unconsumed_tail(self) -> bytes:
        return getattr(self._dec, "unconsumed_tail", b"")


    @property
    def needs_input(self) -> bool:
        return bool(getattr(self._dec, "needs_input", True)) and not self.unconsumed_tail


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        left = self._size - self._out
        if left <= 0:
            return b""
        limit = min(max_length, left) if max_length else left
        try:
            out = self._dec.decompress(data, limit)
        except (lzma.LZMAError, zlib.error, OSError, EOFError) as e:
            raise UnsupportedFormatException(f"corrupt 7z folder data ({e})") from None
        self._out += len(out)
        return out


class _CopyDecoder:
    """Pass-through decoder (a 7z Copy coder), honouring ``max_length``."""


    def __init__(self) -> None:
        self.unconsumed_tail = b""
        self.eof = False


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        data = bytes(data)
        if max_length and len(data) > max_length:
            data, self.unconsumed_tail = data[:max_length], data[max_length:]
        else:
            self.unconsumed_tail = b""
        return data


class SevenZipFolderCodec(Codec):
    """A 7z folder's coder chain (PLAN-7z §4); parameters from ``sevenzip.meta.folder_params``.

    LZMA/LZMA2, optionally behind Delta or a BCJ filter (BCJ before LZMA1 excepted: it is
    reported unsupported), through ``lzma`` ``FORMAT_RAW``; Deflate and BZip2 alone through
    their codecs. Output stops at the folder's unpack size.
    """

    name = "7z-folder"
    resume_class = "start"
    streamable = True
    parametric = True


    def new_decoder(self, params: Optional[Dict[str, Any]] = None) -> Any:
        if not params:
            raise UnsupportedFormatException("7z-folder needs its folder parameters")
        chain, size = params["chain"], int(params["size"])
        last = chain[-1]["name"]
        if last in ("LZMA", "LZMA2"):
            from thirdparty.pparse.lazy.sevenzip.meta import lzma_filters

            return SizedDecoder(lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=lzma_filters(chain)), size)
        if len(chain) == 1 and last == "Copy":
            return SizedDecoder(_CopyDecoder(), size)
        if len(chain) == 1 and last == "Deflate":
            return SizedDecoder(zlib.decompressobj(-zlib.MAX_WBITS), size)
        if len(chain) == 1 and last == "BZip2":
            return SizedDecoder(Bzip2Decoder(), size)
        raise UnsupportedFormatException(f"7z folder chain {[c['name'] for c in chain]} is not supported")


    def decompress(self, raw: bytes, params: Optional[Dict[str, Any]] = None) -> bytes:
        dec = self.new_decoder(params)
        out = dec.decompress(bytes(raw))
        while not dec.eof and not getattr(dec, "needs_input", True):
            more = dec.decompress(b"")
            if not more:
                break
            out += more
        if len(out) < int(params["size"]):  # type: ignore[index]
            raise EndOfDataException("7z folder data ends early", needed=int(params["size"]), available=len(out))  # type: ignore[index]
        return out


def _decode_whole(dec: Any, raw: bytes, what: str) -> bytes:
    """Decode a complete buffer with a streaming decoder; a stream that does not end is truncated."""
    if not len(raw):
        raise EndOfDataException(f"Not enough data to parse {what} header", offset=0)
    out = dec.decompress(bytes(raw))
    if not dec.eof:
        raise EndOfDataException(f"{what} stream ends early")
    return out


_CODECS: Dict[str, Codec] = {}
for _cls in (StoredCodec, DeflateRawCodec, ZlibCodec, GzipCodec, Bzip2Codec, XzCodec, LzmaAloneCodec, SevenZipFolderCodec):
    _codec = _cls()
    for _name in (_codec.name, *_codec.aliases):
        _CODECS[_name] = _codec

CODEC_NAMES = tuple(c.name for c in dict.fromkeys(_CODECS.values()))
ALL_NAMES = tuple(_CODECS)


def codec(name: str) -> Codec:
    """Return the codec called ``name`` (canonical or alias).

    Raises:
        UnknownCodecError: If ``name`` is not in the allow-list.
    """
    found: Optional[Codec] = _CODECS.get(name)
    if found is None:
        raise UnknownCodecError(f"Unknown codec {name!r}; expected one of {ALL_NAMES}")
    return found
