"""The ``stored`` codec: the bytes as they are (aliases ``zip-stored``).
"""

from __future__ import annotations

from thirdparty.pparse.lib.codecs import (
    Codec,
)


class StoredCodec(Codec):
    name = "stored"
    aliases = ("zip-stored",)
    resume_class = "free"


    def decompress(self, raw: bytes) -> bytes:
        return bytes(raw)
