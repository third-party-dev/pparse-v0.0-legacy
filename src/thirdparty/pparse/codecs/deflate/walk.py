"""DEFLATE block boundary walker (PLAN-checkpoints-2-deflate §2).

``DeflateWalker`` finds where DEFLATE blocks start without producing any output.
It decodes block headers and Huffman *symbols only*: it copies no back-references
and computes no checksum; it just counts how many output bytes each symbol makes
(a literal is 1, a match is its length). Stored blocks are skipped in one step.

That is enough to know, for every block, the pair ``(in_bit, out)``: the bit
offset in the compressed stream where the block starts and the number of output
bytes before it. A decompressor can resume at such a pair given the previous 32
KiB of output (the "window"); see ``lib/bits.py`` and the checkpoint layer.

The walker is meant to run **in lockstep** with the C decompressor (``zlib``): the
C stream produces the output, the walker only marks block starts, and both are fed
the same input chunks. It is pure Python, so it runs at a few MB/s of compressed
input (see ``tests/unit/test_deflate_walk.py::test_throughput`` and the plan).

Input arrives in chunks with ``feed``. The walker never raises for lack of input:
it stops at the last complete symbol (or block header) and waits; a problem within
64 bits of the end of the input counts as lack of input. The caller checks ``done``
at the true end of the data and raises ``EndOfDataException`` if it is not set. Bad data raises
``UnsupportedFormatException`` with the bit offset in the message. Its whole
position is a small dict (``state()``/``from_state``) so a walk can resume later,
given the input bytes from ``in_bit // 8`` on.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

WINDOW = 32768


class Boundary(NamedTuple):
    """A block start: ``in_bit`` bits into the stream, ``out`` bytes of output before it."""

    in_bit: int
    out: int


_LBASE = (3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258)
_LEXTRA = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
_DBASE = (
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
    1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
)  # fmt: skip
_DEXTRA = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13)
_CL_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)

_HEADER, _STORED, _SYMBOLS, _DONE = "header", "stored", "symbols", "done"


def _build(lengths: List[int], allow_incomplete: bool) -> tuple:
    """Build a lookup table ``(table, maxbits)``; entries are ``symbol << 4 | length`` (0 = invalid).

    ``allow_incomplete`` follows zlib's ``inflate_table``: literal/length and
    distance codes may be incomplete only when the longest code is 1 bit (a
    single code); code-length codes must always be complete.
    """
    count = [0] * 16
    for n in lengths:
        count[n] += 1
    count[0] = 0
    used = sum(count)
    if used == 0:
        return [0], 0
    left = 1
    for n in range(1, 16):
        left = (left << 1) - count[n]
        if left < 0:
            raise ValueError("over-subscribed code lengths")
    maxbits = max(n for n in range(1, 16) if count[n])
    if left > 0 and not (allow_incomplete and maxbits == 1):
        raise ValueError("incomplete code lengths")
    nxt = [0] * 17
    code = 0
    for n in range(1, 16):
        code = (code + count[n - 1]) << 1
        nxt[n] = code
    table = [0] * (1 << maxbits)
    for sym, n in enumerate(lengths):
        if n:
            c = nxt[n]
            nxt[n] += 1
            rev = int(format(c, f"0{n}b")[::-1], 2)
            table[rev :: 1 << n] = [(sym << 4) | n] * (1 << (maxbits - n))
    return table, maxbits


_FIXED: Optional[tuple] = None


def _fixed() -> tuple:
    global _FIXED
    if _FIXED is None:
        lit = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
        _FIXED = (_build(lit, False), _build([5] * 32, False))
    return _FIXED


class DeflateWalker:
    """Walk a raw DEFLATE stream's blocks (see the module docstring).

    Args:
        start_bit: Bit offset in the stream where the walk begins (a block start).
        start_out: Output bytes produced before ``start_bit``.
        history: Bytes of output history a back-reference may reach at the start
            (``min(start_out, 32768)`` for a restored stream; 0 for a fresh one).
            Defaults to ``min(start_out, WINDOW)``.
        emitted: Whether the boundary at ``start_bit`` is already known to the
            caller (so it is not reported again). Defaults to ``start_out > 0``
            or ``start_bit > 0``.

    Attributes:
        done: Whether the final block has ended.
        out: Output bytes up to ``in_bit``.
        in_bit: Bit offset of the next unprocessed bit.
    """


    def __init__(
        self,
        start_bit: int = 0,
        start_out: int = 0,
        history: Optional[int] = None,
        emitted: Optional[bool] = None,
    ) -> None:
        self.in_bit = start_bit
        self.out = start_out
        self.floor = start_out - (min(start_out, WINDOW) if history is None else history)
        self.done = False
        self._mode = _HEADER
        self._final = False
        self._lit_lengths: Optional[List[int]] = None  # None: fixed Huffman
        self._dist_lengths: Optional[List[int]] = None
        self._stored_left = 0
        self._emitted = (start_bit > 0 or start_out > 0) if emitted is None else emitted
        self._tables: Optional[tuple] = None
        self._base = start_bit // 8  # absolute byte index of _buf[0]
        self._buf = b""


    # ----- state -----
    def state(self) -> Dict[str, Any]:
        """Return a small, plain dict that ``from_state`` turns back into a walker.

        Feed the restored walker the input bytes starting at ``state["in_bit"] // 8``.
        """
        return {
            "in_bit": self.in_bit,
            "out": self.out,
            "floor": self.floor,
            "done": self.done,
            "mode": self._mode,
            "final": self._final,
            "lit_lengths": self._lit_lengths,
            "dist_lengths": self._dist_lengths,
            "stored_left": self._stored_left,
            "emitted": self._emitted,
        }


    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> DeflateWalker:
        walker = cls(state["in_bit"], state["out"])
        walker.floor = state["floor"]
        walker.done = state["done"]
        walker._mode = state["mode"]
        walker._final = state["final"]
        walker._lit_lengths = state["lit_lengths"]
        walker._dist_lengths = state["dist_lengths"]
        walker._stored_left = state["stored_left"]
        walker._emitted = state["emitted"]
        walker._tables = None
        return walker


    # ----- helpers -----
    def _fail(self, message: str, bit: int) -> UnsupportedFormatException:
        return UnsupportedFormatException(f"deflate: {message} at bit {bit}", offset=bit // 8)


    def _tables_for_block(self) -> tuple:
        if self._tables is None:
            if self._lit_lengths is None:
                self._tables = _fixed()
            else:
                self._tables = (_build(self._lit_lengths, True), _build(self._dist_lengths or [], True))
        return self._tables


    def _read_dynamic(self, buf: bytes, p: int, total: int, abs_p: int) -> Optional[tuple]:
        """Parse a dynamic block header whose body starts at local bit ``p``; ``None`` = need more input."""
        if total - p < 14:
            return None
        i = p >> 3
        v = int.from_bytes(buf[i : i + 400], "little") >> (p & 7)
        have = min(total - p, 400 * 8 - (p & 7))
        hlit = (v & 31) + 257
        hdist = ((v >> 5) & 31) + 1
        hclen = ((v >> 10) & 15) + 4
        if hlit > 286 or hdist > 30:
            raise self._fail("too many length or distance symbols", abs_p)
        pos = 14
        if pos + 3 * hclen > have:
            return None
        clen = [0] * 19
        for k in range(hclen):
            clen[_CL_ORDER[k]] = (v >> pos) & 7
            pos += 3
        try:
            ct, cmax = _build(clen, False)
        except ValueError as e:
            raise self._fail(f"bad code length code ({e})", abs_p) from None
        cmask = (1 << cmax) - 1
        lengths: List[int] = []
        n = hlit + hdist
        while len(lengths) < n:
            if pos + cmax > have:
                # May just be short input; the table lookup below needs cmax bits to be sure.
                if pos >= have:
                    return None
            e = ct[(v >> pos) & cmask]
            if not e:
                if pos + cmax > have:
                    return None
                raise self._fail("invalid code length symbol", abs_p)
            ln = e & 15
            sym = e >> 4
            if pos + ln > have:
                return None
            pos += ln
            if sym < 16:
                lengths.append(sym)
                continue
            if sym == 16:
                if not lengths:
                    raise self._fail("repeat with no previous length", abs_p)
                extra, base, val = 2, 3, lengths[-1]
            elif sym == 17:
                extra, base, val = 3, 3, 0
            else:
                extra, base, val = 7, 11, 0
            if pos + extra > have:
                return None
            rep = base + ((v >> pos) & ((1 << extra) - 1))
            pos += extra
            if len(lengths) + rep > n:
                raise self._fail("code lengths overflow", abs_p)
            lengths.extend([val] * rep)
        if lengths[256] == 0:
            raise self._fail("no end-of-block code", abs_p)
        return p + pos, lengths[:hlit], lengths[hlit:]


    # ----- main entry -----
    def feed(self, data: bytes = b"") -> List[Boundary]:
        """Consume more input; return the new boundaries (block starts, then the end).

        Args:
            data: The next input bytes (the first call starts at byte
                ``start_bit // 8``).

        Returns:
            Boundaries found by this call. When the final block ends, the last one
            is the end of the stream (``done`` becomes ``True``).

        Raises:
            UnsupportedFormatException: On invalid DEFLATE data.
        """
        if self.done:
            return []  # input past the end of the stream is not this walker's
        found: List[Boundary] = []
        buf = self._buf + bytes(data)
        base_bit = self._base * 8
        total = len(buf) * 8
        p = self.in_bit - base_bit
        out = self.out
        try:
            while not self.done:
                if self._mode == _HEADER:
                    if not self._emitted:
                        found.append(Boundary(base_bit + p, out))
                        self._emitted = True
                    if total - p < 3:
                        break
                    i = p >> 3
                    bits = (int.from_bytes(buf[i : i + 2], "little") >> (p & 7)) & 7
                    last, btype = bits & 1, bits >> 1
                    if btype == 3:
                        raise self._fail("invalid block type", base_bit + p)
                    if btype == 0:
                        q = (p + 3 + 7) & ~7
                        if total - q < 32:
                            break
                        ln = int.from_bytes(buf[q >> 3 : (q >> 3) + 2], "little")
                        nln = int.from_bytes(buf[(q >> 3) + 2 : (q >> 3) + 4], "little")
                        if ln != (~nln & 0xFFFF):
                            raise self._fail("stored block length mismatch", base_bit + q)
                        p = q + 32
                        self._final, self._stored_left, self._mode = bool(last), ln, _STORED
                    elif btype == 1:
                        p += 3
                        self._final, self._mode = bool(last), _SYMBOLS
                        self._lit_lengths = self._dist_lengths = None
                        self._tables = None
                    else:
                        res = self._read_dynamic(buf, p + 3, total, base_bit + p)
                        if res is None:
                            break
                        p, lit, dist = res
                        if len(lit) <= 256 or not lit[256]:
                            raise self._fail("missing end-of-block code", base_bit + p)
                        self._final, self._mode = bool(last), _SYMBOLS
                        self._lit_lengths, self._dist_lengths = lit, dist
                        self._tables = None
                        try:
                            self._tables_for_block()
                        except ValueError as e:
                            raise self._fail(f"bad Huffman code ({e})", base_bit + p) from None
                elif self._mode == _STORED:
                    n = min(self._stored_left, (total - p) // 8)
                    p += n * 8
                    out += n
                    self._stored_left -= n
                    if self._stored_left:
                        break
                    self._end_block(found, base_bit + p, out)
                else:
                    p, out, ended = self._symbols(buf, p, out, total, base_bit)
                    if not ended:
                        break
                    self._end_block(found, base_bit + p, out)
        finally:
            self.in_bit = base_bit + p
            self.out = out
            drop = max(0, p >> 3)
            self._buf = buf[drop:]
            self._base += drop
        return found


    def tail(self) -> bytes:
        """Once ``done``: the input already fed that follows the stream (from the next byte boundary)."""
        if not self.done:
            raise ValueError("the stream has not ended")
        return self._buf[(self.in_bit + 7) // 8 - self._base :]


    def _end_block(self, found: List[Boundary], bit: int, out: int) -> None:
        if self._final:
            self.done = True
            self._mode = _DONE
            found.append(Boundary(bit, out))
        else:
            self._mode = _HEADER
            self._emitted = False


    def _symbols(self, buf: bytes, p: int, out: int, total: int, base_bit: int) -> tuple:
        """Decode symbols until end-of-block (returns ``ended=True``) or the input runs out."""
        (lt, lbits), (dt, dbits) = self._tables_for_block()
        lmask = (1 << lbits) - 1
        dmask = (1 << dbits) - 1
        floor = self.floor
        lbase, lextra, dbase, dextra = _LBASE, _LEXTRA, _DBASE, _DEXTRA
        from_bytes = int.from_bytes
        while True:
            i = p >> 3
            v = from_bytes(buf[i : i + 8], "little") >> (p & 7)
            e = lt[v & lmask]
            if not e:
                if total - p < 64:
                    return p, out, False
                raise self._fail("invalid literal/length code", base_bit + p)
            q = e & 15
            sym = e >> 4
            if sym < 256:
                if p + q > total:
                    return p, out, False
                p += q
                out += 1
                continue
            if sym == 256:
                if p + q > total:
                    return p, out, False
                return p + q, out, True
            if sym > 285:
                raise self._fail("invalid length symbol", base_bit + p)
            k = sym - 257
            eb = lextra[k]
            length = lbase[k] + ((v >> q) & ((1 << eb) - 1))
            q += eb
            e = dt[(v >> q) & dmask]
            if not e:
                if total - p < 64:
                    return p, out, False
                raise self._fail("invalid distance code", base_bit + p)
            q += e & 15
            ds = e >> 4
            if ds > 29:
                raise self._fail("invalid distance symbol", base_bit + p)
            eb = dextra[ds]
            dist = dbase[ds] + ((v >> q) & ((1 << eb) - 1))
            q += eb
            if p + q > total:
                return p, out, False
            if dist > out - floor:
                raise self._fail("distance too far back", base_bit + p)
            p += q
            out += length


class RestoreShifter:
    """Turn the input from ``in_bit // 8`` on into a stream a decompressor can start at ``in_bit``.

    For a Huffman block the input is shifted right by ``in_bit % 8`` bits
    (``lib/bits.py``). A *stored* block cannot simply be shifted: its padding bits
    run to the next byte boundary of the *original* stream, so a shift would move
    its length fields off the boundary. A stored block's data is byte-aligned in
    the original, so the first byte is rebuilt (BFINAL, block type 0, zero padding)
    and the rest passes through unshifted.

    Args:
        in_bit: The block start (a ``Boundary.in_bit``).
    """


    def __init__(self, in_bit: int) -> None:
        self._k = in_bit % 8
        self._head = b""
        self._stored: Optional[bool] = None
        self._shifter: Any = None


    def feed(self, chunk: bytes, final: bool = False) -> bytes:
        """Return the restored bytes for ``chunk`` (the first call needs two bytes, or ``final``)."""
        from thirdparty.pparse.lib.bits import BitShifter

        if self._stored is None:
            self._head += bytes(chunk)
            if len(self._head) < 2 and not final:
                return b""
            head, self._head = self._head, b""
            bits = int.from_bytes(head[:2], "little") >> self._k
            if (bits >> 1) & 3 == 0:
                self._stored = True
                return bytes([bits & 1]) + head[(self._k + 3 + 7) // 8 :]
            self._stored = False
            self._shifter = BitShifter(self._k)
            return self._shifter.feed(head, final)
        if self._stored:
            return bytes(chunk)
        return self._shifter.feed(chunk, final)
