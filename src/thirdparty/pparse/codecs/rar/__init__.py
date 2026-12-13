"""The parametric ``rar-run`` codec: one decode run of a RAR archive.

``rar5.py`` and ``rar3.py`` are the decoders, ``ppmd7.py`` the PPMd var.H model RAR 3.x uses.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from thirdparty.pparse.lib.codecs import (
    Codec,
)
from thirdparty.pparse.lib.exceptions import EndOfDataException, UnsupportedFormatException


class RarRunCodec(Codec):
    """A RAR decode run: the packed data of one file, or of a chain of solid files (TASK-1 plan §5.2).

    Parameters: ``{"version": 5 | 3, "files": [{"pack": n, "size": m}, ...], "dict": bytes,
    "dict_max": bytes}``. The output is the files' unpacked data, one after the other. The
    decoders are pure Python (``codecs/rar/rar5.py``, ``codecs/rar/rar3.py``): expect a few MB/s at best.
    """

    name = "rar-run"
    resume_class = "start"
    streamable = True
    parametric = True


    def new_decoder(self, params: Optional[Dict[str, Any]] = None) -> Any:
        if not params:
            raise UnsupportedFormatException("rar-run needs its run parameters")
        version = params.get("version")
        try:
            if version == 5:
                from . import rar5

                return rar5.new_decoder(params)
            if version == 3:
                from . import rar3

                return rar3.new_decoder(params)
        except (KeyError, TypeError, ValueError) as e:
            raise UnsupportedFormatException(f"bad rar-run parameters ({e!r})") from None
        raise UnsupportedFormatException(f"rar-run version {version!r} is not supported")


    def decompress(self, raw: bytes, params: Optional[Dict[str, Any]] = None) -> bytes:
        dec = self.new_decoder(params)
        out = bytearray(dec.decompress(bytes(raw)))
        while not dec.eof and not dec.needs_input:
            out += dec.decompress(b"")
        if not dec.eof:
            raise EndOfDataException("rar run data ends early", available=len(out))
        return bytes(out)
