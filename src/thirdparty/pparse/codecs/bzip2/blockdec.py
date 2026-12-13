"""Block-aware decoders for bzip2 (PLAN-bzip2 §4.3, PLAN-checkpoints-2-deflate §3).

A bzip2 block needs no window: it decodes alone (``bzipblocks.decode_block``), so every block
start is a restore point that costs a few numbers. ``Bzip2BlockDecoder`` does its own framing: it
finds each block's end with the C-speed magic search, decodes the block through the stdlib ``bz2``
(which verifies the block CRC), checks the combined CRC at the end of each stream, and reports
every block start as ``(in_bit, out, extra, verify, verify_len)`` in ``block_starts`` (drained by
the caller), where the positions are in the source window's coordinates.

A *restored* decoder starts at a block start (``restored(cp)``): the first source byte it is fed is
``cp.in_bit // 8``, ``extra`` carries the stream's level, the running combined CRC and the block's
CRC (checked on first use: a mismatch raises ``CheckpointError``: the source changed).

It has zlib's decompressor interface (``decompress``, ``eof``, ``unconsumed_tail``,
``needs_input``, ``end_input``) and no ``copy()``.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

from . import blocks as bb

VERIFY_LEN = 4096


def max_block_bits(level: int) -> int:
    """An upper bound on a bzip2 block's size in bits, magic to magic.

    A block holds at most ``level * 100,000`` bytes after the first run-length stage; each
    becomes at most one MTF/RLE2 symbol of at most 20 bits, plus the tables and selectors.
    A candidate end further away than this cannot end the block.
    """
    return (level * 100_000 * 20 + 1_000_000) + 8 * 65536


class Bzip2BlockDecoder:
    """Streaming decoder of concatenated bzip2 streams that reports its block starts."""


    exact = True


    def __init__(self) -> None:
        self._buf = bytearray()  # source bytes from ``_bufbyte`` on that are not consumed yet
        self._bufbyte = 0  # source byte of ``_buf[0]``
        self._bit = 0  # source bit where parsing stands
        self._state = "header"  # header | block | between
        self._level = 0
        self._combined = 0
        self._out = 0  # output bytes produced (absolute, the source window's output coordinates)
        self._members = 0
        self._padding = False
        self._queue = bytearray()
        self._cands: List[int] = []  # magics found after the current block start (absolute bits)
        self._scan = 0  # first bit not searched for magics yet (absolute)
        self._expect_crc: Optional[int] = None  # restored: the CRC the first block must have
        self.unconsumed_tail = b""
        self.block_starts: List[Tuple[int, int, Dict[str, Any], bytes, int]] = []


    @classmethod
    def restored(cls, cp: Any) -> Bzip2BlockDecoder:
        """A decoder starting at the block start ``cp`` (fed the source from ``cp.in_bit // 8``)."""
        dec = cls()
        dec._bufbyte = cp.in_bit // 8
        dec._bit = cp.in_bit
        dec._scan = cp.in_bit
        dec._state = "block"
        dec._level = int(cp.extra["level"])
        dec._combined = int(cp.extra["combined"])
        dec._expect_crc = int(cp.extra["crc"])
        dec._out = cp.out
        return dec


    # ----- decoder protocol -----
    @property
    def eof(self) -> bool:
        """Whether the input so far ends exactly between streams (after at least one)."""
        return self._members > 0 and self._state == "between" and not self._buf


    @property
    def needs_input(self) -> bool:
        return not self._queue


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        if data:
            self._buf += data
        self._advance_while_empty()
        return self._take(max_length)


    def end_input(self) -> bytes:
        """The source has ended: whatever can be decoded now is returned (a cut block is not an error here)."""
        out = bytearray()
        while True:
            out += self._take(0)
            if not self._advance_while_empty():
                break
        return bytes(out)


    def _take(self, max_length: int) -> bytes:
        n = len(self._queue) if not max_length else min(max_length, len(self._queue))
        out = bytes(self._queue[:n])
        del self._queue[:n]
        return out


    # ----- framing -----
    def _advance_while_empty(self) -> bool:
        progressed = False
        while not self._queue and self._step():
            progressed = True
        return progressed


    def _consume_to(self, bit: int) -> None:
        """Move the parse position to ``bit`` and drop the bytes before it."""
        self._bit = bit
        drop = bit // 8 - self._bufbyte
        if drop > 0:
            del self._buf[:drop]
            self._bufbyte += drop


    def _have_bits(self, n: int) -> bool:
        return (self._bufbyte + len(self._buf)) * 8 - self._bit >= n


    def _rel(self, bit: int) -> int:
        return bit - self._bufbyte * 8


    def _step(self) -> bool:
        if self._state == "header":
            if len(self._buf) < bb.HEADER_LEN:
                if self._buf and not bytes(self._buf[:3]).startswith(b"BZh"[: len(self._buf)]):
                    raise UnsupportedFormatException(f"bad bzip2 header {bytes(self._buf)!r}")
                return False
            head = bytes(self._buf[: bb.HEADER_LEN])
            if head[:3] != b"BZh" or not 0x31 <= head[3] <= 0x39:
                raise UnsupportedFormatException(f"bad bzip2 header {head!r}")
            self._level = head[3] - 0x30
            self._combined = 0
            self._consume_to(self._bit + 8 * bb.HEADER_LEN)
            self._state = "block"
            return True
        if self._state == "block":
            return self._step_block()
        return self._step_between()


    def _step_block(self) -> bool:
        if not self._have_bits(bb.MAGIC_BITS):
            return False
        rel = self._rel(self._bit)
        magic = bb.bits(self._buf, rel, bb.MAGIC_BITS)
        if magic == bb.EOS_MAGIC:
            if not self._have_bits(bb.MAGIC_BITS + bb.CRC_BITS):
                return False
            combined = bb.bits(self._buf, rel + bb.MAGIC_BITS, bb.CRC_BITS)
            if combined != self._combined:
                raise UnsupportedFormatException("bzip2 combined CRC mismatch")
            if self._expect_crc is not None:
                from thirdparty.pparse.lib.checkpoints import CheckpointError

                raise CheckpointError("a bzip2 restore point holds an end-of-stream record, not a block")
            self._consume_to(-(-(self._bit + bb.MAGIC_BITS + bb.CRC_BITS) // 8) * 8)
            self._members += 1
            self._state = "between"
            return True
        if magic != bb.BLOCK_MAGIC:
            if self._expect_crc is not None:
                from thirdparty.pparse.lib.checkpoints import CheckpointError

                raise CheckpointError("a bzip2 restore point is not at a block start")
            raise UnsupportedFormatException("bzip2 data is neither a block nor the end of the stream")
        if not self._have_bits(bb.MAGIC_BITS + bb.CRC_BITS):
            return False
        crc = bb.bits(self._buf, rel + bb.MAGIC_BITS, bb.CRC_BITS)
        if self._expect_crc is not None and crc != self._expect_crc:
            from thirdparty.pparse.lib.checkpoints import CheckpointError

            raise CheckpointError("the bzip2 block at a restore point has changed")
        self._find_candidates()
        while self._cands and self._cands[0] < self._bit + bb.MAGIC_BITS:
            self._cands.pop(0)  # the block's own magic (found while scanning past the end of the last stream)
        limit = self._bit + max_block_bits(self._level)
        while self._cands:
            end = self._cands[0]
            if end > limit:
                raise UnsupportedFormatException(f"corrupt bzip2 block at bit {self._bit} (no valid end within the largest block size)")
            try:
                out = self._decode(self._bit, end)
            except UnsupportedFormatException:
                if bb.bits(self._buf, self._rel(end), bb.MAGIC_BITS) == bb.EOS_MAGIC:
                    raise  # the block is bounded by the end-of-stream record: it is corrupt
                self._cands.pop(0)  # a block magic inside the block's data: the block continues
                continue
            self._expect_crc = None
            verify = hashlib.sha256(out[:VERIFY_LEN]).digest()[:8]
            extra = {"level": self._level, "combined": self._combined, "crc": crc}
            self.block_starts.append((self._bit, self._out, extra, verify, min(VERIFY_LEN, len(out))))
            self._combined = (((self._combined << 1) | (self._combined >> 31)) & 0xFFFFFFFF) ^ crc
            self._out += len(out)
            self._queue += out
            self._consume_to(end)
            self._cands.pop(0)
            return True
        if (self._bufbyte + len(self._buf)) * 8 > limit + bb.MAGIC_BITS:
            raise UnsupportedFormatException(f"corrupt bzip2 block at bit {self._bit} (no valid end within the largest block size)")
        return False


    def _find_candidates(self) -> None:
        """Search the buffered bits for more magics past the current block's own magic."""
        start = max(self._scan, self._bit + bb.MAGIC_BITS)
        total = (self._bufbyte + len(self._buf)) * 8
        if start + bb.MAGIC_BITS > total:
            return
        base = self._bufbyte * 8
        for pos, _magic in bb.find_magics(self._buf, start - base):
            self._cands.append(base + pos)
        self._scan = total - bb.MAGIC_BITS + 1


    def _decode(self, start: int, end: int) -> bytes:
        rel_start, rel_end = self._rel(start), self._rel(end)
        lo = rel_start // 8
        sub = bytes(self._buf[lo : (rel_end + 7) // 8])
        return bb.decode_block(sub, self._level, rel_start - lo * 8, rel_end - lo * 8)


    def _step_between(self) -> bool:
        if not self._buf:
            return False
        if self._padding or self._buf[0] == 0:
            if any(self._buf):
                raise UnsupportedFormatException("data after bzip2 stream padding")
            self._padding = True
            self._consume_to(self._bit + 8 * len(self._buf))
            return False
        head = bytes(self._buf[: bb.HEADER_LEN])
        if len(head) < bb.HEADER_LEN:
            if b"BZh".startswith(head[:3]):
                return False  # a cut next stream header: more may come
            raise UnsupportedFormatException("data after the bzip2 stream is not another stream")
        if not bb.looks_like_header(head):
            raise UnsupportedFormatException("data after the bzip2 stream is not another stream")
        self._state = "header"
        return True
