"""The ``lz4`` codec: LZ4 frames, decoded in pure Python (no lz4 package).

``frame.py`` is the streaming frame decoder, ``block.py`` the block decoder and ``xxh32.py``
the frame checksum. Decode only. Resume class ``start``: no persistent checkpoints yet
(frames with independent blocks could later restore at block starts, as bzip2 and xz do);
in-session checkpoints work because the decoder can ``copy()`` itself.
"""

from __future__ import annotations

from typing import Any

from thirdparty.pparse.lib.codecs import Codec, decode_whole

from .frame import MAGIC_BYTES, Lz4FrameDecoder

__all__ = ["Lz4Codec", "Lz4FrameDecoder", "MAGIC_BYTES"]


class Lz4Codec(Codec):
    name = "lz4"
    resume_class = "start"
    streamable = True
    checkpointable = True
    multi_member = True


    def new_decoder(self) -> Any:
        return Lz4FrameDecoder()


    def decompress(self, raw: bytes) -> bytes:
        return decode_whole(Lz4FrameDecoder(), raw, "lz4")
