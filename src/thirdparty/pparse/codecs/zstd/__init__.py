"""Bounded single-frame Zstandard decoding via the standard library."""

from __future__ import annotations

from thirdparty.pparse.lib.codecs import Codec
from thirdparty.pparse.lib.exceptions import EndOfDataException, UnsupportedFormatException

MAX_DECODED = 64 << 20


class _Decoder:
    def __init__(self) -> None:
        try:
            from compression import zstd
        except ImportError:
            raise UnsupportedFormatException("Zstandard codec unavailable on this Python") from None
        self._decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 26})
        self._error = zstd.ZstdError

    @property
    def eof(self) -> bool:
        return self._decoder.eof

    @property
    def needs_input(self) -> bool:
        return self._decoder.needs_input

    @property
    def unused_data(self) -> bytes:
        return self._decoder.unused_data

    @property
    def unconsumed_tail(self) -> bytes:
        return b""

    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        try:
            return self._decoder.decompress(data, max_length or -1)
        except self._error as error:
            raise UnsupportedFormatException(f"invalid Zstandard frame: {error}") from error


class ZstdCodec(Codec):
    name = "zstd"
    streamable = True

    def new_decoder(self) -> _Decoder:
        return _Decoder()

    def decompress(self, raw: bytes) -> bytes:
        decoder = self.new_decoder()
        data = decoder.decompress(raw, MAX_DECODED + 1)
        if len(data) > MAX_DECODED:
            raise UnsupportedFormatException("Zstandard frame exceeds decoded byte limit")
        if not decoder.eof:
            raise EndOfDataException("Zstandard frame ends early")
        if decoder.unused_data:
            raise UnsupportedFormatException("trailing bytes after Zstandard frame")
        return data
