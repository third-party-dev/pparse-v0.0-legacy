"""bzip2 block primitives shared by the codec and the parser (PLAN-bzip2 §3-4).

A bzip2 stream is ``BZh``+level, then bit-aligned blocks (each begins with the 48-bit magic
``0x314159265359``), then an end-of-stream record (magic ``0x177245385090`` and the combined CRC).
Blocks are independent, so a block decodes on its own when its bits are wrapped in a synthesized
one-block stream (``synthesize``).
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

BLOCK_MAGIC = 0x314159265359
EOS_MAGIC = 0x177245385090
MASK48 = (1 << 48) - 1
HEADER_LEN = 4
MAGIC_BITS = 48
CRC_BITS = 32


def _patterns(magic: int) -> List[bytes]:
    """The 5 fully determined middle bytes of ``magic`` at each of the 8 bit alignments."""
    return [(magic << (8 - s)).to_bytes(7, "big")[1:6] for s in range(8)]


_PATTERNS = {BLOCK_MAGIC: _patterns(BLOCK_MAGIC), EOS_MAGIC: _patterns(EOS_MAGIC)}


def find_magics(data: bytes, start_bit: int = 0, end_bit: Optional[int] = None) -> Iterator[Tuple[int, int]]:
    """Yield ``(bit_position, magic)`` for every block or end-of-stream magic in ``data``, in order.

    ``bytes.find`` (C speed) locates the 5 determined middle bytes at each of the 8
    alignments; the two edge bytes are then confirmed. Positions are absolute bit offsets
    into ``data`` and at least ``start_bit``.
    """
    n = len(data)
    limit = n * 8 if end_bit is None else min(end_bit, n * 8)
    hits: List[Tuple[int, int]] = []
    for magic, pats in _PATTERNS.items():
        for s, pat in enumerate(pats):
            j = max(1, (start_bit // 8))  # window starts at byte j-1; the middle begins at byte j
            while True:
                j = data.find(pat, j)
                if j < 0:
                    break
                pos = (j - 1) * 8 + s
                if pos >= start_bit and pos + MAGIC_BITS <= limit and len(data) >= j + 6:
                    window = int.from_bytes(data[j - 1 : j + 6], "big")
                    if (window >> (8 - s)) & MASK48 == magic:
                        hits.append((pos, magic))
                j += 1
    yield from sorted(set(hits))


def bits(data: bytes, start: int, length: int) -> int:
    """The ``length`` bits starting at bit ``start`` (MSB first) as an integer."""
    first, last = start // 8, (start + length + 7) // 8
    chunk = int.from_bytes(data[first:last], "big")
    drop = (last - first) * 8 - (start - first * 8) - length
    return (chunk >> drop) & ((1 << length) - 1)


def synthesize(level: int, block: int, block_bits: int, block_crc: int) -> bytes:
    """A complete one-block bzip2 stream: header, the block's bits, end-of-stream magic, CRC, padding.

    For a single block the combined CRC equals the block CRC, so the decoder checks both.
    """
    acc = int.from_bytes(b"BZh" + bytes([0x30 + level]), "big")
    acc = (acc << block_bits) | block
    acc = (acc << MAGIC_BITS) | EOS_MAGIC
    acc = (acc << CRC_BITS) | block_crc
    total = HEADER_LEN * 8 + block_bits + MAGIC_BITS + CRC_BITS
    pad = -total % 8
    return (acc << pad).to_bytes((total + pad) // 8, "big")


def looks_like_header(head: bytes) -> bool:
    """Whether ``head`` starts with ``BZh`` and a level digit 1-9."""
    return len(head) >= HEADER_LEN and head[:3] == b"BZh" and 0x31 <= head[3] <= 0x39


def decode_block(data: bytes, level: int, start_bit: int, end_bit: int) -> bytes:
    """Decode the single block whose bits are ``[start_bit, end_bit)`` of ``data`` (from its magic to the next magic).

    Raises:
        UnsupportedFormatException: If the block is corrupt (including a CRC mismatch).
    """
    import bz2

    from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

    length = end_bit - start_bit
    block = bits(data, start_bit, length)
    crc = (block >> (length - MAGIC_BITS - CRC_BITS)) & ((1 << CRC_BITS) - 1)
    dec = bz2.BZ2Decompressor()
    try:
        out = dec.decompress(synthesize(level, block, length, crc))
    except (OSError, EOFError, ValueError) as e:
        raise UnsupportedFormatException(f"corrupt bzip2 block at bit {start_bit} ({e})") from None
    if not dec.eof:
        raise UnsupportedFormatException(f"bzip2 block at bit {start_bit} did not decode to a complete stream")
    return out
