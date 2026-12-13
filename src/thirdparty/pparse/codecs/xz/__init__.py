"""The ``xz`` and ``lzma-alone`` codecs. ``blockdec.py`` is the xz decoder that reports block starts.
"""

from __future__ import annotations

import lzma
from typing import Any

from thirdparty.pparse.lib.codecs import (
    Codec,
    FramedDecoder,
    decode_whole,
)


class XzDecoder(FramedDecoder):
    """Streaming decoder of concatenated xz streams (zero stream padding between them is skipped)."""

    MAGIC = b"\xfd7zXZ"
    FACTORY = staticmethod(lambda: lzma.LZMADecompressor(lzma.FORMAT_XZ))
    ERRORS = (lzma.LZMAError,)
    NAME = "xz"
    SKIP_ZEROS = True


class LzmaAloneDecoder(FramedDecoder):
    """Streaming decoder of one legacy ``.lzma`` (LZMA_Alone) stream."""

    MAGIC = b""
    FACTORY = staticmethod(lambda: lzma.LZMADecompressor(lzma.FORMAT_ALONE))
    ERRORS = (lzma.LZMAError,)
    NAME = "lzma-alone"
    MULTI = False


class XzCodec(Codec):
    name = "xz"
    resume_class = "boundary"
    streamable = True
    multi_member = True


    def new_block_decoder(self) -> Any:
        """A decoder that reports its block starts (persistent checkpoints, ``blockdec.py``)."""
        from .blockdec import XzBlockDecoder

        return XzBlockDecoder()


    def new_decoder(self) -> Any:
        return XzDecoder()


    def decompress(self, raw: bytes) -> bytes:
        return decode_whole(XzDecoder(), raw, "xz")


class LzmaAloneCodec(Codec):
    name = "lzma-alone"
    resume_class = "start"
    streamable = True


    def new_decoder(self) -> Any:
        return LzmaAloneDecoder()


    def decompress(self, raw: bytes) -> bytes:
        return decode_whole(LzmaAloneDecoder(), raw, "lzma-alone")
