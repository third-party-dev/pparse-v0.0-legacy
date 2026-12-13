"""LZ4 block decoding in pure Python.

Written from the LZ4 block format description
(https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md). A block is a run of sequences:
a token (high nibble: literal length, low nibble: match length - 4; 15 means more length bytes
follow, each added, until one is not 255), the literals, a little-endian u16 offset (never 0),
then the match is copied from ``offset`` bytes back (overlapping copies repeat the pattern).
The last sequence has literals only.

Every length and offset comes from untrusted input: literals must fit in the block, offsets
must point inside the output so far (plus the dictionary, the previous 64 KiB of a frame with
linked blocks), and the output never exceeds ``max_out``. The end-of-block rules for encoders
(last 5 bytes are literals, last match starts 12 bytes before the end) are not enforced, as
the reference decoder does not need them for correctness.
"""

from __future__ import annotations

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

MIN_MATCH = 4


def _corrupt(why: str) -> UnsupportedFormatException:
    return UnsupportedFormatException(f"corrupt lz4 data ({why})")


def decode_block(src: bytes, dictionary: bytes = b"", max_out: int = 4 << 20) -> bytes:
    """Decode one compressed LZ4 block.

    Args:
        src: The block's compressed bytes (exactly the block, nothing after it).
        dictionary: Output that precedes this block and that matches may reach back into
            (at most the last 64 KiB is reachable: offsets are u16).
        max_out: Most output bytes the block may produce (the frame's block maximum size).

    Raises:
        UnsupportedFormatException: The block is not valid LZ4 data or produces more than
            ``max_out`` bytes.
    """
    src = bytes(src)
    n = len(src)
    dictionary = bytes(dictionary[-0x10000:])
    out = bytearray(dictionary)
    base = len(out)
    limit = base + max_out
    i = 0
    if n == 0:
        raise _corrupt("empty block")
    while True:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                if i >= n:
                    raise _corrupt("literal length runs past the block")
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        if lit:
            if i + lit > n:
                raise _corrupt("literals run past the block")
            if len(out) + lit > limit:
                raise _corrupt(f"block output exceeds {max_out} bytes")
            out += src[i : i + lit]
            i += lit
        if i == n:
            break  # the last sequence: literals only
        if i + 2 > n:
            raise _corrupt("match offset runs past the block")
        offset = src[i] | src[i + 1] << 8
        i += 2
        if offset == 0:
            raise _corrupt("match offset 0")
        if offset > len(out):
            raise _corrupt(f"match offset {offset} reaches before the start of the data")
        ml = token & 15
        if ml == 15:
            while True:
                if i >= n:
                    raise _corrupt("match length runs past the block")
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        ml += MIN_MATCH
        if len(out) + ml > limit:
            raise _corrupt(f"block output exceeds {max_out} bytes")
        start = len(out) - offset
        if offset >= ml:
            out += out[start : start + ml]
        else:
            pattern = bytes(out[start:])  # ``offset`` bytes, repeated
            out += (pattern * (ml // offset + 1))[:ml]
        if i == n:
            raise _corrupt("block ends after a match (the last sequence must be literals only)")
    return bytes(out[base:])
