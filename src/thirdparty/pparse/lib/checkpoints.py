"""Persistent decoder checkpoints for DEFLATE-family codecs (PLAN-checkpoints-2-deflate §3-§8).

A ``DerivedData`` over ``deflate-raw``, ``zlib`` or ``gzip`` can keep a
``CheckpointIndex``: every block boundary found by the walker, a 32 KiB window
every ``spacing`` bytes of output (plus pinned points), gzip member starts (free
checkpoints: a fresh member decode, no window), and the **frontier**, the
furthest point a later session can resume from. The index is saved inline in
the XML document (``xmlio``); there is never a sidecar file.

Positions are relative to the ``DerivedData`` source window: ``in_bit`` is a bit
offset into the compressed bytes, ``out`` a byte offset into the output.

Restoring (``restore_decoder``) builds a decoder that, fed the source bytes from
``in_bit // 8`` on, produces the output from ``out`` on:

- a windowed checkpoint: ``RestoredInflater``: the window given as ``zdict`` and,
  for a boundary inside a byte, a synthetic block that keeps the source's byte
  alignment (``aligned_prefix``), so later stored blocks decode and the input
  left after the stream is in source bytes. If this Python's zlib does not apply
  ``zdict`` to raw streams (``zdict_works`` checks once per process), the window
  is replayed as a stored block instead and its output dropped.
- a gzip member start: a fresh ``GzipDecoder`` at the member header.

The walk also records where each gzip member's trailer starts (``member_ends``).
Restores no longer need it (they are exact), but a decoder that cannot place its
member end raises ``CheckpointError``; the caller then discards that checkpoint
and uses an earlier one.
"""

from __future__ import annotations

import bisect
import hashlib
import logging
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from thirdparty.pparse.codecs.deflate.walk import WINDOW, Boundary, DeflateWalker
from .exceptions import EndOfDataException, UnsupportedFormatException

log = logging.getLogger(__name__)


class CheckpointError(Exception):
    """A restored decoder cannot go on (e.g. a gzip member whose trailer position is unknown)."""


BLOCK_CODECS = ("bzip2", "xz")  # independent blocks: every block start is a windowless restore point
BLOCK_EXTRA = {"bzip2": ("level", "combined", "crc"), "xz": ("flags",)}  # what a block restore needs
CODECS = ("deflate-raw", "zlib", "gzip") + BLOCK_CODECS  # codecs with a persistent index (the audit allow-list)
VERIFY_LEN = 4096


# ----- records and policy -----


@dataclass(frozen=True)
class Checkpoint:
    """A point where decoding can restart.

    Attributes:
        in_bit: Bit offset in the source window (a gzip member start: the header, ``8 * byte``).
        out: Output bytes before it.
        window: Up to 32 KiB of output before ``out`` (empty for a member start or ``out == 0``).
        verify: ``sha256(output[out : out + verify_len])[:8]``, checked on first use.
        verify_len: Bytes covered by ``verify``.
        extra: ``member`` and ``member_out`` (gzip); ``start=True`` for a member start.
        pinned: Exempt from ``max_windows`` thinning.
    """

    in_bit: int
    out: int
    window: bytes = b""
    verify: bytes = b""
    verify_len: int = 0
    extra: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    pinned: bool = False


    @property
    def member_start(self) -> bool:
        return bool(self.extra.get("start"))


DEFAULT_MAX_RATIO = {
    "deflate-raw": 1032,
    "zlib": 1032,
    "gzip": 1032,
    "bzip2": 50_000,
    "xz": 10_000,
    "lzma-alone": 10_000,
    "7z-folder": 50_000,  # the largest of its coders' limits (bzip2)
    "lz4": 256,  # one match-length byte adds at most 255 output bytes
    "rar-run": 50_000,  # RAR5 can reach about 32,800:1 (a 4,100-byte match from one bit); PPMd on RAR4 goes higher
}
REPEAT_PREFIX = 64 * 1024


@dataclass
class CheckpointPolicy:
    """How checkpoints are taken (decisions D2, D3).

    Attributes:
        persist: Walk the stream and keep windows (opt-in: the walker runs at Python speed).
        spacing: Output bytes between windows.
        min_stream: Streams shorter than this keep no windows in a saved document.
        max_windows: Windows per stream in a saved document (pinned ones excepted).
        max_transform_depth: Transforms (derived streams) allowed above any byte
            (PLAN-checkpoints-3-paths §6); deeper is refused.
        max_ratio: Output/input ratio per codec above which decoding stops as a suspected
            compression bomb (``ratio_grace`` bytes of output first). DEFLATE's maximum
            is 1032:1; xz/LZMA reach about 7000:1 on zeros; bzip2's run-length stage
            reaches 849,000:1 on zeros, so its 50,000:1 default rejects some genuine
            files (flagged in the plan).
        ratio_grace: Output bytes before the ratio is checked.
        repeat_check: Refuse a transform whose input (first 64 KiB and length) equals an
            enclosing transform's (self-reproducing archives).
    """

    persist: bool = False
    spacing: int = 4 << 20
    min_stream: int = 8 << 20
    max_windows: int = 256
    max_transform_depth: int = 8
    max_ratio: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_MAX_RATIO))
    ratio_grace: int = 1 << 20
    repeat_check: bool = True


    def ratio_limit(self, codec: str) -> Optional[int]:
        return self.max_ratio.get(codec)


_DEFAULT_POLICY = CheckpointPolicy()


def default_policy() -> CheckpointPolicy:
    """The policy new ``DerivedData`` objects get (``set_default_policy`` changes it)."""
    return _DEFAULT_POLICY


def set_default_policy(policy: CheckpointPolicy) -> CheckpointPolicy:
    """Set the process-wide default policy; return the previous one."""
    global _DEFAULT_POLICY
    old, _DEFAULT_POLICY = _DEFAULT_POLICY, policy
    return old


def verify_digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()[:8]


class CheckpointIndex:
    """Boundaries, checkpoints, gzip members and the frontier of one derived stream."""


    def __init__(self, codec: str, spacing: int = 4 << 20) -> None:
        self.codec = codec
        self.spacing = spacing
        self.boundaries: List[Tuple[int, int]] = []  # (in_bit, out), block starts in stream order
        self._bouts: List[int] = []
        self.checkpoints: List[Checkpoint] = []  # windowed, sorted by out
        self.members: Dict[int, Tuple[int, int]] = {}  # gzip member index -> (header byte, out)
        self.member_ends: Dict[int, int] = {}  # gzip member index -> byte where its trailer starts
        self.frontier: Optional[Checkpoint] = None
        self.complete = False
        self.out_length: Optional[int] = None
        self.dropped = 0
        self.pin_targets: Set[int] = set()  # outs whose boundary the walk has not reached yet
        self.persist = False  # the stream was walked with ``policy.persist``; a loaded index keeps walking
        self.policy: Optional[CheckpointPolicy] = None  # the stream's policy when ``persist`` (saved with it)


    @property
    def blockwise(self) -> bool:
        """Whether every block start is a windowless checkpoint (``BLOCK_CODECS``), so there are no walked boundaries."""
        return self.codec in BLOCK_CODECS


    # ----- boundaries -----
    def add_boundary(self, in_bit: int, out: int) -> bool:
        """Record a block start; ``False`` if it is not past the last one (already known)."""
        if self.boundaries and in_bit <= self.boundaries[-1][0]:
            return False
        self.boundaries.append((in_bit, out))
        self._bouts.append(out)
        return True


    def boundaries_from(self, out: int) -> int:
        """Index of the first boundary whose ``out`` is at least ``out``."""
        return bisect.bisect_left(self._bouts, out)


    def last_boundary_at_or_before(self, out: int) -> int:
        """Index of the last boundary with ``b.out <= out`` (-1 if none)."""
        return bisect.bisect_right(self._bouts, out) - 1


    def walked_to(self) -> int:
        """Output offset of the last known boundary (0 if none)."""
        return self._bouts[-1] if self._bouts else 0


    # ----- members -----
    def add_member(self, index: int, in_byte: int, out: int) -> None:
        self.members.setdefault(index, (in_byte, out))


    def member_at(self, in_bit: int) -> Optional[Tuple[int, int, int]]:
        """``(index, header byte, out)`` of the gzip member holding ``in_bit``, if known."""
        best = None
        for i, (byte, out) in self.members.items():
            if byte * 8 <= in_bit and (best is None or byte > best[1]):
                best = (i, byte, out)
        return best


    # ----- checkpoints -----
    def add_checkpoint(self, cp: Checkpoint) -> None:
        for i, old in enumerate(self.checkpoints):
            if old.in_bit == cp.in_bit:
                if cp.pinned and not old.pinned:
                    self.checkpoints[i] = cp
                return
        outs = [c.out for c in self.checkpoints]  # bisect.insort(key=) needs Python 3.10
        self.checkpoints.insert(bisect.bisect_right(outs, cp.out), cp)


    def windowed_at(self, in_bit: int) -> Optional[Checkpoint]:
        for cp in self.checkpoints:
            if cp.in_bit == in_bit:
                return cp
        return None


    def last_window_before(self, out: int) -> int:
        """``out`` of the last windowed checkpoint at or before ``out`` (0: the stream start)."""
        best = 0
        for cp in self.checkpoints:
            if cp.out <= out:
                best = max(best, cp.out)
        return best


    def restore_points(self) -> List[Checkpoint]:
        """Every persistent restore point: windows, member starts and the frontier."""
        points = list(self.checkpoints)
        for i, (byte, out) in self.members.items():
            if i > 0 or byte > 0:
                points.append(Checkpoint(8 * byte, out, extra={"member": i, "member_out": out, "start": True}))
        if self.frontier is not None:
            points.append(self.frontier)
        return points


    def discard(self, cp: Checkpoint) -> None:
        """Drop a checkpoint that failed its ``verify`` (the source changed)."""
        self.checkpoints = [c for c in self.checkpoints if c.in_bit != cp.in_bit]
        if self.frontier is not None and self.frontier.in_bit == cp.in_bit:
            self.frontier = None
        if cp.member_start:
            self.members.pop(cp.extra.get("member", -1), None)
            self.member_ends.pop(cp.extra.get("member", -1), None)


    def window_bytes(self) -> int:
        return sum(len(c.window) for c in self.checkpoints)


    def spill(self) -> int:
        """Drop every unpinned window (boundaries, members and the frontier stay); return how many."""
        keep = [c for c in self.checkpoints if c.pinned]
        n = len(self.checkpoints) - len(keep)
        self.checkpoints = keep
        return n


    def set_frontier(self, cp: Checkpoint) -> None:
        """Move the frontier forward (on a tie in output, to the later input position)."""
        if self.frontier is None or (cp.out, cp.in_bit) > (self.frontier.out, self.frontier.in_bit):
            self.frontier = cp


# ----- zdict self-check and restore -----

_ZDICT_OK: Optional[bool] = None


def zdict_works() -> bool:
    """Whether this zlib applies ``zdict`` to a raw (``wbits < 0``) inflater (checked once per process)."""
    global _ZDICT_OK
    if _ZDICT_OK is None:
        try:
            zd = bytes(range(256)) * 8
            payload = zd[300:900] + zd[1000:1700]
            c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, zd)
            raw = c.compress(payload) + c.flush()
            _ZDICT_OK = zlib.decompressobj(-15, zdict=zd).decompress(raw) == payload
        except (zlib.error, TypeError, ValueError):
            _ZDICT_OK = False
        if not _ZDICT_OK:
            log.warning("zlib does not apply zdict to raw DEFLATE; checkpoints replay windows as stored blocks")
    return _ZDICT_OK


def stored_prefix(window: bytes) -> bytes:
    """A non-final stored DEFLATE block holding ``window`` (it ends on a byte boundary)."""
    if len(window) > 0xFFFF:
        raise ValueError("window too large for one stored block")
    n = len(window)
    return b"\x00" + struct.pack("<HH", n, n ^ 0xFFFF) + window


class _Bits:
    """LSB-first bit writer (DEFLATE order)."""


    def __init__(self) -> None:
        self.value, self.n = 0, 0


    def bits(self, value: int, n: int) -> None:
        self.value |= value << self.n
        self.n += n


    def code(self, code: int, n: int) -> None:
        """A Huffman code: written from its most significant bit."""
        self.bits(int(format(code, f"0{n}b")[::-1], 2), n)


def _canonical(lengths: List[int]) -> Dict[int, Tuple[int, int]]:
    """Canonical Huffman codes ``{symbol: (code, length)}`` for code lengths (RFC 1951 §3.2.2)."""
    top = max(lengths)
    count = [0] * (top + 1)
    for n in lengths:
        if n:
            count[n] += 1
    code, start = 0, [0] * (top + 2)
    for n in range(1, top + 1):
        code = (code + count[n - 1]) << 1
        start[n] = code
    out = {}
    for sym, n in enumerate(lengths):
        if n:
            out[sym] = (start[n], n)
            start[n] += 1
    return out


_LIT9 = _canonical([9] * 256 + [1])  # every literal 9 bits, end-of-block 1 bit: a complete code
_CL = _canonical([0, 2] + [0] * 7 + [1] + [0] * 6 + [2])  # code-length symbols 1 (2 bits), 9 (1 bit), 16 (2 bits)
_CL_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)


def aligned_prefix(window: bytes, k: int) -> Tuple[bytes, int]:
    """A non-final DEFLATE block that ends ``k`` bits into its last byte (``0 < k < 8``).

    Every literal of its dynamic code is 9 bits (1 mod 8), so 0-7 literals set the
    block's length mod 8. The literals re-emit the last bytes of ``window`` (zero bytes
    before the stream start when the window is shorter), so with ``zdict`` set to the
    rest of the window the history after the block is exactly the window.

    Returns:
        ``(block, n)``: the block's bytes (its last byte holds ``k`` bits, the rest are zero)
        and the number of literals it emits.
    """
    w = _Bits()
    w.bits(0, 1)  # BFINAL = 0
    w.bits(2, 2)  # dynamic Huffman
    w.bits(0, 5)  # HLIT: 257 literal/length codes
    w.bits(0, 5)  # HDIST: 1 distance code
    w.bits(18 - 4, 4)  # HCLEN: 18 code-length code lengths
    lengths = {1: 2, 9: 1, 16: 2}
    for sym in _CL_ORDER[:18]:
        w.bits(lengths.get(sym, 0), 3)
    w.code(*_CL[9])  # literal 0: 9 bits, then 255 more by "repeat previous" (3-6 at a time)
    left = 255
    while left:
        r = min(6, left)
        if left - r in (1, 2):
            r = left - 3
        w.code(*_CL[16])
        w.bits(r - 3, 2)
        left -= r
    w.code(*_CL[1])  # end-of-block: 1 bit
    w.code(*_CL[1])  # the single distance code: 1 bit (unused)
    n = (k - (w.n + 1)) % 8
    tail = (bytes(n) + window)[len(window) :] if n else b""
    for b in tail:
        w.code(*_LIT9[b])
    w.code(*_LIT9[256])
    assert w.n % 8 == k
    return w.value.to_bytes((w.n + 7) // 8, "little"), n


class RestoredInflater:
    """A raw DEFLATE decoder that starts at a block boundary, fed the source bytes from ``in_bit // 8``.

    The source keeps its byte alignment: for a boundary ``k`` bits into a byte, a
    synthetic block (``aligned_prefix``) that ends ``k`` bits into its last byte is
    put in front, and that last byte is merged with the source's first. Stored blocks
    later in the stream (whose padding follows the *source's* byte boundaries) then
    decode correctly, and ``unused_data`` is always in source bytes. (Shifting the
    input instead breaks at the first later stored block.) The prefix's output is
    dropped.

    Behaves like a ``zlib`` decompress object (``decompress``, ``eof``,
    ``unused_data``, ``copy``) with its unconsumed input kept inside (``needs_input``).
    """


    exact = True  # ``unused_data`` is in source bytes


    def __init__(self, in_bit: int, window: bytes, use_zdict: Optional[bool] = None) -> None:
        self._k = in_bit % 8
        self._start = in_bit // 8  # source byte of the first input
        self._fed = 0  # source bytes fed
        self._orig = b""  # the last source bytes fed: enough to cover the unconsumed input
        self._tail = b""
        self._lead = b""
        self._merge = 0
        self._drop = 0  # prefix output still to drop
        self._first = True
        self.unconsumed_tail = b""
        zd = window
        if self._k:
            block, n = aligned_prefix(window, self._k)
            self._lead, self._merge, self._drop = block[:-1], block[-1], n
            zd = window[: len(window) - n] if len(window) >= n else b""
        if use_zdict is None:
            use_zdict = zdict_works()
        if zd and use_zdict:
            self._dec = zlib.decompressobj(-zlib.MAX_WBITS, zdict=zd)
        else:
            self._dec = zlib.decompressobj(-zlib.MAX_WBITS)
            if zd and self._dec.decompress(stored_prefix(zd)) != zd:
                raise UnsupportedFormatException("stored-block window replay failed")


    @property
    def eof(self) -> bool:
        return self._dec.eof


    @property
    def unused_data(self) -> bytes:
        return self._dec.unused_data


    @property
    def needs_input(self) -> bool:
        return not self._tail


    def remainder_from(self, byte: int) -> Optional[bytes]:
        """The source bytes fed from ``byte`` on (``None`` if they are no longer kept)."""
        n = self._start + self._fed - byte
        if n < 0 or n > len(self._orig):
            return None
        return self._orig[len(self._orig) - n :]


    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        if data:
            data = bytes(data)
            self._fed += len(data)
            self._orig += data
            if self._first:
                self._first = False
                if self._k:
                    data = self._lead + bytes([self._merge | (data[0] & (0xFF << self._k) & 0xFF)]) + data[1:]
            self._tail += data
        out = self._run(max_length)
        keep = len(self._tail) + len(self._dec.unused_data) + 4
        if len(self._orig) > keep:
            self._orig = self._orig[-keep:]
        return out


    def end_input(self) -> bytes:
        """The source has ended (nothing is held back; kept for the decoder protocol)."""
        return self._run(0)


    def _run(self, max_length: int) -> bytes:
        out = b""
        while not self._dec.eof:
            try:
                got = self._dec.decompress(self._tail, (max_length + self._drop) if max_length else 0)
            except zlib.error as e:
                raise UnsupportedFormatException(f"corrupt deflate data after a checkpoint ({e})") from None
            self._tail = self._dec.unconsumed_tail
            if self._drop:
                cut = min(self._drop, len(got))
                got, self._drop = got[cut:], self._drop - cut
            out += got
            if self._drop == 0 or not self._tail:
                break
        return out


    def copy(self) -> RestoredInflater:
        other = RestoredInflater.__new__(RestoredInflater)
        other.__dict__.update(self.__dict__)
        other._dec = self._dec.copy()
        return other


def is_exact(head: bytes, in_bit: int) -> bool:
    """Whether a restore at ``in_bit`` maps the DEFLATE end to one source byte (see the module docstring).

    ``head`` is the two source bytes at ``in_bit // 8``.
    """
    k = in_bit % 8
    if k == 0:
        return True
    if len(head) < 2:
        return False
    return (int.from_bytes(head[:2], "little") >> (k + 1)) & 3 == 0  # a stored block


def restore_decoder(codec: str, cp: Checkpoint, index: Optional[CheckpointIndex] = None) -> Any:
    """A decoder that, fed the source from ``cp.in_bit // 8``, yields the output from ``cp.out``.

    ``index`` supplies gzip member ends (looked up when the member ends, so a walk
    running alongside can still find it).
    """
    from thirdparty.pparse.codecs.deflate import GzipDecoder

    if codec in BLOCK_CODECS:
        from thirdparty.pparse.codecs.bzip2.blockdec import Bzip2BlockDecoder
        from thirdparty.pparse.codecs.xz.blockdec import XzBlockDecoder

        return (Bzip2BlockDecoder if codec == "bzip2" else XzBlockDecoder).restored(cp)
    if codec == "gzip":
        member = cp.extra.get("member", 0)
        if cp.member_start:
            dec = GzipDecoder()
            dec._members = member
            return dec
        ends = index.member_ends if index is not None else {}
        return GzipDecoder.restored(
            RestoredInflater(cp.in_bit, cp.window), member, cp.out - cp.extra["member_out"], lambda: ends.get(member)
        )
    if codec in ("deflate-raw", "zlib"):
        return RestoredInflater(cp.in_bit, cp.window)
    raise ValueError(f"codec {codec!r} has no persistent checkpoints")


# ----- the walk driver -----


class WalkDriver:
    """Walk a source window's DEFLATE data, in step with decoding, and report what it finds.

    Fed the source bytes in order (``feed``), it parses the codec's framing (the
    zlib header; each gzip member's header and trailer) and runs a
    ``DeflateWalker`` on each DEFLATE stream. ``feed`` returns the new block
    starts and gzip member starts. It can start at the stream start, a gzip
    member start or a block boundary (``from_checkpoint``).
    """


    def __init__(self, codec: str) -> None:
        self.codec = codec
        self.pos = 0  # next source byte this driver expects
        self.walked = 0
        self.done = False
        self._buf = b""
        self._walker: Optional[DeflateWalker] = None
        self._member = 0
        self._member_out = 0
        self._out = 0
        self._mode = "header" if codec in ("zlib", "gzip") else "deflate"
        self.ends: Dict[int, int] = {}
        if self._mode == "deflate":
            self._walker = DeflateWalker()


    @classmethod
    def from_checkpoint(cls, codec: str, cp: Checkpoint) -> WalkDriver:
        d = cls(codec)
        d._member = cp.extra.get("member", 0)
        d._member_out = cp.extra.get("member_out", 0)
        d._out = cp.out
        if cp.member_start:
            d.pos, d._mode, d._walker = cp.in_bit // 8, "header", None
        else:
            d.pos, d._mode = cp.in_bit // 8, "deflate"
            history = min(cp.out - d._member_out, WINDOW)
            d._walker = DeflateWalker(cp.in_bit, cp.out, history=history, emitted=True)
        return d


    def feed(self, chunk: bytes, start: int) -> Tuple[List[Boundary], List[Tuple[int, int, int]]]:
        """Feed source bytes ``chunk`` that begin at byte ``start``; overlaps with earlier input are skipped.

        Gzip member ends found are added to ``ends`` (member index -> trailer byte).

        Returns:
            ``(boundaries, members)``: new block starts, and new gzip member starts
            as ``(index, header byte, out)``.

        Raises:
            UnsupportedFormatException: On invalid data (the caller may stop walking).
        """
        if self.done or start + len(chunk) <= self.pos:
            return [], []
        if start > self.pos:
            raise ValueError(f"walk gap: expected byte {self.pos}, got {start}")
        new = bytes(chunk[self.pos - start :])
        self.walked += len(new)
        self.pos += len(new)
        return self._run(new)


    def _run(self, data: bytes) -> Tuple[List[Boundary], List[Tuple[int, int, int]]]:
        bounds: List[Boundary] = []
        members: List[Tuple[int, int, int]] = []
        buf = self._buf + data
        base = self.pos - len(buf)  # source byte of buf[0]
        self._buf = b""
        while buf and not self.done:
            if self._mode == "deflate":
                assert self._walker is not None
                found = self._walker.feed(buf)
                buf = b""
                if self._walker.done:
                    bounds.extend(found[:-1])  # the last one is the stream end, not a block start
                    self._out = self._walker.out
                    buf = self._walker.tail()
                    base = self.pos - len(buf)
                    self.ends[self._member] = base
                    self._walker = None
                    self._mode = "trailer"
                    if self.codec != "gzip":
                        self.done = True  # zlib/deflate-raw: one stream
                else:
                    bounds.extend(found)
            elif self._mode == "trailer":
                if len(buf) < 8:
                    break
                buf, base = buf[8:], base + 8
                self._member += 1
                self._mode = "header"
            else:  # header
                if self.codec == "zlib":
                    if len(buf) < 2:
                        break
                    if buf[1] & 0x20:  # FDICT: a preset dictionary the walk cannot know
                        self.done = True
                        break
                    buf, base = buf[2:], base + 2
                else:
                    if buf[0] == 0 and self._member > 0:
                        self.done = True  # zero padding after the last member
                        break
                    from thirdparty.pparse.codecs.deflate import gzip_header_length

                    try:
                        n = gzip_header_length(buf)
                    except EndOfDataException:
                        break
                    members.append((self._member, base, self._out))
                    self._member_out = self._out
                    buf, base = buf[n:], base + n
                self._walker = DeflateWalker(8 * base, self._out, history=0, emitted=False)
                self._mode = "deflate"
        self._buf = buf if not self.done else b""
        return bounds, members


# ----- saving: modes and caps (decision D1) -----

SAVE_MODES = ("full", "boundaries", "none")
CHECKPOINT_INLINE_MAX = 64 << 20


def encode_window(window: bytes) -> str:
    import base64

    return base64.b64encode(zlib.compress(window)).decode("ascii")


def decode_window(text: str) -> bytes:
    import base64

    return zlib.decompress(base64.b64decode(text.encode("ascii")))


@dataclass
class SavePlan:
    """What a save writes for one index (the live index is never changed by saving)."""

    index: CheckpointIndex
    size: int  # stream output size, for the per-document budget (largest streams lose windows first)
    spacing: int
    dropped: int
    windows: List[Checkpoint]
    boundaries: bool
    encoded: Dict[int, str] = field(default_factory=dict)  # in_bit -> encoded window


    def window_cost(self) -> int:
        return sum(len(self.encoded[c.in_bit]) for c in self.windows)


def save_plan(idx: CheckpointIndex, policy: CheckpointPolicy, mode: str, size: int) -> Optional[SavePlan]:
    """Apply the save mode, ``min_stream`` and ``max_windows`` to ``idx``; ``None`` if nothing is worth writing.

    ``max_windows``: while there are more windows, the spacing doubles and every other
    unpinned window is dropped. Streams that ended under ``min_stream`` keep only pinned
    windows. ``boundaries`` keeps boundaries and the frontier; ``none`` only the frontier.
    """
    if mode not in SAVE_MODES:
        raise ValueError(f"checkpoints must be one of {SAVE_MODES}")
    windows = list(idx.checkpoints) if mode == "full" else []
    if mode == "boundaries" and idx.blockwise:
        windows = list(idx.checkpoints)  # block checkpoints are the boundaries (no window to leave out)
    spacing = idx.spacing
    if idx.complete and idx.out_length is not None and idx.out_length < policy.min_stream:
        windows = [c for c in windows if c.pinned]
    while len([c for c in windows if c.window]) > policy.max_windows:  # block checkpoints cost nothing: kept
        unpinned = [c for c in windows if not c.pinned and c.window]
        if not unpinned:
            break
        keep = {c.in_bit for c in unpinned[::2]}
        windows = [c for c in windows if c.pinned or not c.window or c.in_bit in keep]
        spacing *= 2
    dropped = idx.dropped + len(idx.checkpoints) - len(windows)
    boundaries = mode != "none"
    useful_members = len(idx.members) > 1 or any(v != (0, 0) for v in idx.members.values()) or idx.member_ends
    if not (windows or idx.frontier or idx.pin_targets or (boundaries and (idx.boundaries or useful_members))):
        return None
    plan = SavePlan(idx, size, spacing, dropped, windows, boundaries)
    plan.encoded = {c.in_bit: encode_window(c.window) for c in windows}
    return plan


def apply_budget(plans: List[SavePlan], budget: int) -> None:
    """Drop windows from the largest streams first until the encoded windows fit ``budget``.

    Boundaries and frontiers are always kept.
    """
    total = sum(p.window_cost() for p in plans)
    for plan in sorted(plans, key=lambda p: p.size, reverse=True):
        if total <= budget:
            break
        heavy = [c for c in plan.windows if c.window]
        if heavy:
            total -= plan.window_cost()
            plan.dropped += len(heavy)
            plan.windows = [c for c in plan.windows if not c.window]  # block checkpoints cost a few bytes: kept
            total += plan.window_cost()


def check_index(idx: CheckpointIndex) -> List[str]:
    """Consistency problems of an index (the audit's checkpoint check)."""
    problems = []
    if idx.codec not in CODECS:
        problems.append(f"codec {idx.codec!r} has no persistent checkpoints")
    bits = [b[0] for b in idx.boundaries]
    outs = [b[1] for b in idx.boundaries]
    if bits != sorted(set(bits)) or outs != sorted(outs):
        problems.append("boundaries are not increasing")
    for cp in idx.checkpoints:
        if idx.codec == "gzip" and ("member" not in cp.extra or "member_out" not in cp.extra):
            problems.append(f"gzip checkpoint at output {cp.out} has no member")
        if idx.blockwise and cp.window:
            problems.append(f"block checkpoint at output {cp.out} has a window")
        missing = [k for k in BLOCK_EXTRA.get(idx.codec, ()) if not isinstance(cp.extra.get(k), int)]
        if missing:
            problems.append(f"block checkpoint at output {cp.out} lacks {', '.join(missing)}")
        if len(cp.window) > WINDOW:
            problems.append(f"window at output {cp.out} is {len(cp.window)} bytes (> {WINDOW})")
        if not cp.verify or not cp.verify_len:
            problems.append(f"checkpoint at output {cp.out} has no verify")
    if idx.frontier is not None and idx.blockwise:
        missing = [k for k in BLOCK_EXTRA[idx.codec] if not isinstance(idx.frontier.extra.get(k), int)]
        if missing:
            problems.append(f"frontier lacks {', '.join(missing)}")
    if idx.frontier is not None and idx.checkpoints and idx.frontier.out < max(c.out for c in idx.checkpoints):
        problems.append("the frontier is behind the last checkpoint")
    return problems
