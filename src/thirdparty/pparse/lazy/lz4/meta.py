"""LZ4 frame file helpers (TASK-18.15): descriptor check and payload names.

The layout is in ``codecs/lz4/frame.py`` (LZ4 frame format). A file may start with skippable
frames (magic ``0x184D2A50``-``0x184D2A5F``, u32 LE size, data) before the first LZ4 frame.
"""

from __future__ import annotations

import struct
from typing import Optional, Tuple

from thirdparty.pparse.codecs.lz4.frame import (
    BD_RESERVED,
    BLOCK_MAX,
    FLG_CONTENT_SIZE,
    FLG_DICT_ID,
    FLG_RESERVED,
    LEGACY_MAGIC,
    MAGIC,
    SKIPPABLE_MAX,
    SKIPPABLE_MIN,
)
from thirdparty.pparse.codecs.lz4.xxh32 import xxh32

EXTENSIONS = (".lz4", ".tlz4")
MAX_SKIPS = 16  # skippable frames looked through before the first LZ4 frame


def descriptor(head: bytes, at: int) -> Optional[dict]:
    """The frame descriptor at ``at`` (just after the magic) if it is complete and valid, else ``None``."""
    if len(head) < at + 3:
        return None
    flg, bd = head[at], head[at + 1]
    size = 2 + (8 if flg & FLG_CONTENT_SIZE else 0) + (4 if flg & FLG_DICT_ID else 0)
    if len(head) < at + size + 1:
        return None
    if flg >> 6 != 1 or flg & FLG_RESERVED or bd & BD_RESERVED or (bd >> 4) & 7 not in BLOCK_MAX:
        return None
    if (xxh32(head[at : at + size]) >> 8) & 0xFF != head[at + size]:
        return None
    return {"flg": flg, "block_max": BLOCK_MAX[(bd >> 4) & 7], "dict_id": bool(flg & FLG_DICT_ID)}


def first_frame(head: bytes) -> Tuple[str, int]:
    """What ``head`` starts with: ``("frame", offset of the magic)``, ``("legacy", 0)``, ``("cut", offset)`` or ``("none", 0)``.

    Skippable frames are followed (at most ``MAX_SKIPS``) while they fit in ``head``.
    """
    at = 0
    for _ in range(MAX_SKIPS + 1):
        if len(head) < at + 4:
            return ("cut", at) if at else ("none", 0)
        (magic,) = struct.unpack_from("<I", head, at)
        if magic == MAGIC:
            return "frame", at
        if magic == LEGACY_MAGIC and at == 0:
            return "legacy", 0
        if SKIPPABLE_MIN <= magic <= SKIPPABLE_MAX:
            if len(head) < at + 8:
                return "cut", at
            at += 8 + struct.unpack_from("<I", head, at + 4)[0]
            continue
        return "none", 0
    return "none", 0


def payload_name(archive_name: str) -> str:
    """Name of the decompressed payload: ``.lz4`` stripped, ``.tlz4`` gives ``.tar``, else ``<name>.out``."""
    base = archive_name.replace("\\", "/").rsplit("/", 1)[-1]
    low = base.lower()
    if low.endswith(".tlz4") and len(base) > 5:
        return base[:-5] + ".tar"
    if low.endswith(".lz4") and len(base) > 4:
        return base[:-4]
    return (base or "payload") + ".out"
