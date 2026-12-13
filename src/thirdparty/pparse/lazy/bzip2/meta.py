"""bzip2 helpers (PLAN-bzip2 §3-4): block magics, a C-speed bit-level magic search, single-block synthesis.

A bzip2 file is ``BZh``+level, then bit-aligned blocks (each begins with the 48-bit magic
``0x314159265359``), then an end-of-stream record (magic ``0x177245385090`` and the combined CRC).
Blocks are independent, so a block can be decoded on its own by wrapping its bits in a
synthesized one-block stream (``decode_block``).
"""

from __future__ import annotations



from thirdparty.pparse.codecs.bzip2.blocks import (  # noqa: F401  (re-exported)
    BLOCK_MAGIC,
    CRC_BITS,
    EOS_MAGIC,
    HEADER_LEN,
    MAGIC_BITS,
    MASK48,
    bits,
    decode_block,
    find_magics,
    looks_like_header,
    synthesize,
)


def payload_name(archive_name: str) -> str:
    """Name of the decompressed payload: the archive name without ``.bz2`` (``.tbz``/``.tbz2``/``.tb2`` give ``.tar``)."""
    base = archive_name.replace("\\", "/").rsplit("/", 1)[-1]
    low = base.lower()
    for ext in (".tbz2", ".tbz", ".tb2"):
        if low.endswith(ext):
            return base[: -len(ext)] + ".tar"
    if low.endswith(".bz2"):
        return base[: -len(".bz2")] or "payload"
    return base + ".out" if base else "payload"
