"""The parametric ``7z-folder`` codec: one coder chain of a 7z archive.
"""

from __future__ import annotations

import lzma
import zlib
from typing import Any, Dict, Optional

from thirdparty.pparse.codecs.bzip2 import Bzip2Decoder
from thirdparty.pparse.lib.codecs import (
    Codec,
)
from thirdparty.pparse.lib.exceptions import EndOfDataException, UnsupportedFormatException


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
