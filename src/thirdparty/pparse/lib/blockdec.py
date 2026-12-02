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

from . import bzipblocks as bb
from .exceptions import UnsupportedFormatException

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
                from .checkpoints import CheckpointError

                raise CheckpointError("a bzip2 restore point holds an end-of-stream record, not a block")
            self._consume_to(-(-(self._bit + bb.MAGIC_BITS + bb.CRC_BITS) // 8) * 8)
            self._members += 1
            self._state = "between"
            return True
        if magic != bb.BLOCK_MAGIC:
            if self._expect_crc is not None:
                from .checkpoints import CheckpointError

                raise CheckpointError("a bzip2 restore point is not at a block start")
            raise UnsupportedFormatException("bzip2 data is neither a block nor the end of the stream")
        if not self._have_bits(bb.MAGIC_BITS + bb.CRC_BITS):
            return False
        crc = bb.bits(self._buf, rel + bb.MAGIC_BITS, bb.CRC_BITS)
        if self._expect_crc is not None and crc != self._expect_crc:
            from .checkpoints import CheckpointError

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


# ----- xz -----

_XZ_MAGIC = b"\xfd7zXZ\x00"


class XzBlockDecoder:
    """Streaming decoder of concatenated xz streams that reports its block starts.

    A framing walk (stream header, block headers, LZMA2 chunk headers, padding, checks, index,
    footer) runs in step with decoding. It gives every block's start and its output offset
    without decoding (an LZMA2 chunk header carries its sizes), and decides which bytes the
    stdlib ``LZMADecompressor(FORMAT_XZ)`` is fed, one decompressor per stream. liblzma verifies
    each block's check (and the index, in a stream decoded from its start).

    A *restored* decoder starts at a block start (``restored(cp)``; the first source byte it is
    fed is ``cp.in_bit // 8``): the decompressor is given a synthesized stream header (``extra``
    holds the stream flags) and the blocks that follow; the original index, which lists blocks
    this decoder never saw, is skipped, not fed.

    ``block_starts`` entries are ``(in_bit, out, extra, verify, verify_len)``, reported once the
    block's first ``VERIFY_LEN`` bytes (or all of its output) have been produced.
    """


    exact = True


    def __init__(self) -> None:
        import lzma

        self._lzma = lzma
        self._buf = bytearray()
        self._pos = 0  # source byte of ``_buf[0]``
        self._state = "shdr"
        self._out = 0  # output offset the walk has reached (sum of the chunk sizes walked)
        self._eout = 0  # output the engine has produced
        self._members = 0
        self._check = 0  # check size of the current stream
        self._flags = 0
        self._engine: Any = None
        self._feeding = True
        self._feed: List[Tuple[str, bytes]] = []
        self._skip = 0  # bytes of the current block body (or tail) still to pass through
        self._block_bytes = 0
        self._block_known = False  # the block header gave the sizes: no chunk walk
        self._caps: List[Dict[str, Any]] = []
        self._restored = False
        self._first_block_done = True
        self._first_end: Any = None  # restored: output offset where the first block ends (the walk's view)
        self._raised_stop = False
        self.unconsumed_tail = b""
        self.block_starts: List[Tuple[int, int, Dict[str, Any], bytes, int]] = []


    @classmethod
    def restored(cls, cp: Any) -> XzBlockDecoder:
        import struct
        import zlib

        dec = cls()
        dec._pos = cp.in_bit // 8
        dec._state = "bhdr"
        dec._out = dec._eout = cp.out
        dec._flags = int(cp.extra["flags"])
        dec._check = _check_size(dec._flags & 0x0F)
        flags = dec._flags.to_bytes(2, "big")
        header = _XZ_MAGIC + flags + struct.pack("<I", zlib.crc32(flags) & 0xFFFFFFFF)
        dec._feed.append(("new", header))
        dec._restored = True
        dec._first_block_done = False
        return dec


    # ----- decoder protocol -----
    @property
    def eof(self) -> bool:
        return (
            self._members > 0
            and self._state == "between"
            and not self._buf
            and not self._feed
            and (self._engine is None or self._engine.eof)
        )


    @property
    def needs_input(self) -> bool:
        if self._feed:
            return False
        eng = self._engine
        return eng is None or eng.eof or eng.needs_input


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        if data:
            self._buf += data
            self._walk()
        return self._pump(max_length)


    def end_input(self) -> bytes:
        """The source has ended: report the block starts still waiting for their first output."""
        out = self._pump(0)
        for cap in self._caps:
            self._finish(cap)
        self._caps = []
        return out


    # ----- the engine -----
    def _fail(self, message: str) -> Exception:
        from .checkpoints import CheckpointError

        if self._restored and not self._first_block_done:
            return CheckpointError(message)
        if self._restored and self._first_end is not None and self._eout < self._first_end:
            return CheckpointError(message)  # the engine is still inside the first block (the walk runs ahead)
        return UnsupportedFormatException(message)


    def _pump(self, max_length: int) -> bytes:
        out = bytearray()
        lzma = self._lzma
        while not max_length or len(out) < max_length:
            room = max_length - len(out) if max_length else -1
            eng = self._engine
            if eng is not None and eng.eof:
                self._engine = eng = None
            try:
                if eng is not None and not eng.needs_input:
                    chunk = eng.decompress(b"", room)
                elif self._feed:
                    kind, data = self._feed.pop(0)
                    if kind == "new":
                        self._engine = eng = lzma.LZMADecompressor(lzma.FORMAT_XZ)
                    if eng is None:
                        raise UnsupportedFormatException("xz data outside a stream")
                    chunk = eng.decompress(data, room)
                elif eng is not None and eng.needs_input and self._stopped():
                    self._engine = None  # a restored stream's blocks are all fed; its index is skipped
                    continue
                else:
                    break
            except lzma.LZMAError as e:
                raise self._fail(f"corrupt xz data ({e})") from None
            if chunk:
                self._emit(chunk)
                out += chunk
        return bytes(out)


    def _stopped(self) -> bool:
        return self._raised_stop and not self._feed


    def _emit(self, chunk: bytes) -> None:
        start = self._eout
        self._eout += len(chunk)
        keep = []
        for cap in self._caps:
            lo, hi = max(cap["out"], start), min(cap["out"] + VERIFY_LEN, self._eout)
            if hi > lo:
                cap["got"] += chunk[lo - start : hi - start]
            if len(cap["got"]) >= VERIFY_LEN:
                self._finish(cap)
            else:
                keep.append(cap)
        self._caps = keep


    def _finish(self, cap: Dict[str, Any]) -> None:
        got = bytes(cap["got"])
        verify = hashlib.sha256(got).digest()[:8]
        self.block_starts.append((cap["in_bit"], cap["out"], cap["extra"], verify, len(got)))


    # ----- the walk -----
    def _feed_bytes(self, n: int) -> None:
        """Pass the first ``n`` buffered bytes on to the engine (if this stream feeds it) and drop them."""
        if n <= 0:
            return
        if self._feeding:
            self._feed.append(("data", bytes(self._buf[:n])))
        del self._buf[:n]
        self._pos += n


    def _drop_bytes(self, n: int) -> None:
        del self._buf[:n]
        self._pos += n


    def _walk(self) -> None:
        while self._step():
            pass


    def _step(self) -> bool:
        from thirdparty.pparse.lazy.xz import meta  # the container's own format helpers

        state = self._state
        buf = self._buf
        if state == "shdr":
            if len(buf) < meta.STREAM_HEADER_LEN:
                n = min(len(buf), len(_XZ_MAGIC))
                if bytes(buf[:n]) != _XZ_MAGIC[:n]:
                    raise UnsupportedFormatException("bad xz magic")
                return False
            head = bytes(buf[: meta.STREAM_HEADER_LEN])
            info = meta.parse_stream_header(head)  # validates magic and flag CRC
            self._flags = int.from_bytes(info["flags"], "big")
            self._check = _check_size(info["check_type"])
            self._feeding = True
            self._raised_stop = False
            self._feed.append(("new", b""))
            self._feed_bytes(meta.STREAM_HEADER_LEN)
            self._state = "bhdr"
            return True
        if state == "bhdr":
            if not buf:
                return False
            if buf[0] == 0:
                self._state = "index"
                if self._restored and self._feeding and self._members == 0:
                    self._feeding = False  # the original index lists blocks this decoder never saw
                    self._raised_stop = True
                return True
            try:
                binfo = meta.parse_block_header(bytes(buf[: (buf[0] + 1) * 4]))
            except UnsupportedFormatException as e:
                raise self._fail(str(e)) from None
            if binfo is None:
                return False
            filters = [f["id"] for f in binfo["filters"]]
            if not filters or filters[-1] != meta.LZMA2_ID:
                raise UnsupportedFormatException("xz block does not end in an LZMA2 filter")
            extra = {"flags": self._flags}
            self._caps.append({"in_bit": self._pos * 8, "out": self._out, "extra": extra, "got": bytearray()})
            self._block_bytes = binfo["header_size"]
            self._block_known = binfo["comp_size"] is not None and binfo["uncomp_size"] is not None
            if self._block_known:
                self._skip = binfo["comp_size"]
                self._out += binfo["uncomp_size"]
            self._feed_bytes(binfo["header_size"])
            self._state = "body"
            return True
        if state == "body":
            return self._step_body()
        if state == "tail":
            pad = (-self._block_bytes) % 4
            need = pad + self._check
            if len(buf) < need:
                return False
            self._feed_bytes(need)
            if not self._first_block_done:
                self._first_end = self._out
            self._first_block_done = True
            self._state = "bhdr"
            return True
        if state == "index":
            got = meta.parse_index(bytes(buf))
            if got is None:
                return False
            _records, total, _ok = got
            self._feed_bytes(total)
            self._state = "footer"
            return True
        if state == "footer":
            if len(buf) < meta.FOOTER_LEN:
                return False
            if bytes(buf[10:12]) != meta.FOOTER_MAGIC:
                raise UnsupportedFormatException("bad xz footer magic")
            self._feed_bytes(meta.FOOTER_LEN)
            self._members += 1
            self._state = "between"
            self._feeding = True
            return True
        # between streams: zero padding (multiple of 4), then the next stream or the end
        stripped = len(buf) - len(bytes(buf).lstrip(b"\0"))
        if stripped:
            self._drop_bytes(stripped)
            return True
        if not buf:
            return False
        if len(buf) < len(_XZ_MAGIC):
            if _XZ_MAGIC.startswith(bytes(buf)):
                return False  # a cut next stream header
            raise UnsupportedFormatException("data after the xz stream is not another stream")
        if bytes(buf[: len(_XZ_MAGIC)]) != _XZ_MAGIC:
            raise UnsupportedFormatException("data after the xz stream is not another stream")
        self._state = "shdr"
        return True


    def _step_body(self) -> bool:
        buf = self._buf
        if self._skip:
            n = min(self._skip, len(buf))
            if n == 0:
                return False
            self._skip -= n
            self._block_bytes += n
            self._feed_bytes(n)
            return True
        if self._block_known:
            self._state = "tail"
            return True
        if not buf:
            return False
        c = buf[0]
        if c == 0:
            self._block_bytes += 1
            self._feed_bytes(1)
            self._state = "tail"
            return True
        if c in (1, 2):
            if len(buf) < 3:
                return False
            size = int.from_bytes(buf[1:3], "big") + 1
            hdr, comp, uncomp = 3, size, size
        elif c >= 0x80:
            hdr = 6 if (c >> 5) & 3 >= 2 else 5
            if len(buf) < hdr:
                return False
            uncomp = (((c & 0x1F) << 16) | int.from_bytes(buf[1:3], "big")) + 1
            comp = int.from_bytes(buf[3:5], "big") + 1
        else:
            raise UnsupportedFormatException(f"invalid LZMA2 control byte {c:#x}")
        self._out += uncomp
        self._block_bytes += hdr
        self._skip = comp
        self._feed_bytes(hdr)
        return True


def _check_size(check_type: int) -> int:
    return (0, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64)[check_type]
