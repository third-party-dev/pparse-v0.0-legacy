"""The ``bzip2`` codec. ``blocks.py`` finds and decodes single blocks; ``blockdec.py`` is the decoder that reports block starts.
"""

from __future__ import annotations

import bz2
from typing import Any

from thirdparty.pparse.lib.codecs import (
    Codec,
    FramedDecoder,
    all_zero,
    decode_member,
)
from thirdparty.pparse.lib.exceptions import EndOfDataException


class Bzip2Decoder(FramedDecoder):
    """Streaming decoder of one or more concatenated bzip2 streams."""

    MAGIC = b"BZh"
    FACTORY = staticmethod(bz2.BZ2Decompressor)
    ERRORS = (OSError, EOFError)
    NAME = "bzip2"


class Bzip2Codec(Codec):
    name = "bzip2"
    resume_class = "boundary"
    streamable = True
    multi_member = True


    def new_block_decoder(self) -> Any:
        """A decoder that reports its block starts (persistent checkpoints, ``blockdec.py``)."""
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
            if parts and view[pos] == 0 and all_zero(view[pos:]):
                break  # zero padding after the last stream
            data, pos = decode_member(bz2.BZ2Decompressor(), view, pos, "bzip2")
            parts.append(data)
        return b"".join(parts)
