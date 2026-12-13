"""RAR 5.0 decompression in pure Python: LZ77 with Huffman-coded blocks, and the output filters.

``Rar5Decoder`` decodes one *decode run*: the packed data of one file, or of a chain of solid
files, concatenated (headers left out). The window and the repeat-distance cache carry from one
file of the run to the next; the bit reader starts again at each file. It has the streaming
decoder interface of ``lib/codecs.py`` (``decompress(chunk, max_length)``, ``eof``,
``needs_input``, ``unconsumed_tail``) and is used through the ``rar-run`` codec.

Written from the RAR 5.0 technical note and libarchive's reader (BSD); not from UnRAR.

Layout of a packed file, as decoded here:

```text
block:  u8 flags   bits 0-2 = valid bits in the last byte, minus 1
                   bits 3-5 = number of size bytes, minus 1 (1..3)
                   bit 6    = last block of the file     bit 7 = Huffman tables follow
        u8 check   0x5A ^ flags ^ each size byte
        size       1..3 bytes, little-endian: bytes of block data
        data       [tables] symbols, read as a bit stream, most significant bit first
tables: 20 lengths of the length code, 4 bits each (15 then n: n = 0 is a length of 15,
        otherwise n + 2 zeros); then 430 code lengths written with that code
        (16, 17: repeat the previous length 3 + 3 bits / 11 + 7 bits times;
         18, 19: zeros, same counts): 306 main, 64 distance, 16 low distance, 44 repeat length.
main symbol: < 256 literal; 256 filter; 257 repeat the last match; 258..261 match at one of
        the four last distances (length from the repeat-length code); >= 262 match.
```

A filter names a span of the *file's* output that is transformed before it is given out
(delta, x86 E8 / E8E9 call addresses, ARM BL addresses). The window keeps the untransformed bytes.

Not supported (reported, never guessed): the RAR 7 variant of the algorithm (compression
version 1), files of unknown unpacked size, and a window larger than ``dict_max``.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any, List, Optional, Sequence, Tuple

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

NC, DC, LDC, RC, BC = 306, 64, 16, 44, 20
TABLE_SIZE = NC + DC + LDC + RC
FILTER_DELTA, FILTER_E8, FILTER_E8E9, FILTER_ARM = 0, 1, 2, 3
FILTER_MAX = 0x400000  # longest span a filter may cover
DICT_MAX = 256 << 20  # default limit on the window
_BATCH = 64 << 10  # output bytes decoded per step
_SLACK = 32  # bytes that must be buffered past the read position inside an incomplete block
_TABLE_NEED = 4096  # bytes of an incomplete block that must be buffered before its tables are read

Table = Tuple[List[int], int, List[int], List[int], List[int], int]


def huffman_table(lengths: Sequence[int], quick_bits: int) -> Table:
    """Decoding table of a canonical Huffman code with code lengths 0..15.

    Returns:
        ``(quick, quick_bits, decode_len, decode_pos, symbols, size)``: ``quick`` maps the next
        ``quick_bits`` bits to ``length << 16 | symbol`` (0 when the code is longer);
        ``decode_len[n]`` is the first 16-bit value that is not a code of at most ``n`` bits.

    Raises:
        UnsupportedFormatException: If the lengths describe more codes than fit (over-subscribed).
    """
    count = [0] * 16
    for length in lengths:
        count[length] += 1
    count[0] = 0
    space = 0
    for n in range(1, 16):
        space = (space + count[n]) << 1
    if space > 65536:
        raise UnsupportedFormatException("corrupt rar data (over-subscribed Huffman code)")
    decode_len = [0] * 16
    decode_pos = [0] * 16
    upper = 0
    for n in range(1, 16):
        upper += count[n]
        decode_len[n] = upper << (16 - n)
        decode_pos[n] = decode_pos[n - 1] + count[n - 1]
        upper <<= 1
    size = len(lengths)
    symbols = [0] * size
    at = list(decode_pos)
    quick = [0] * (1 << quick_bits)
    for symbol, length in enumerate(lengths):
        if not length:
            continue
        place = at[length]
        at[length] = place + 1
        symbols[place] = symbol
        if length <= quick_bits:
            code = decode_len[length - 1] + ((place - decode_pos[length]) << (16 - length))
            first = code >> (16 - quick_bits)
            entry = length << 16 | symbol
            for i in range(first, first + (1 << (quick_bits - length))):
                quick[i] = entry
    return quick, quick_bits, decode_len, decode_pos, symbols, size


_EMPTY = huffman_table([0], 7)


def delta_filter(data: bytes, channels: int) -> bytes:
    """Undo the delta filter: ``channels`` interleaved streams of byte differences."""
    out = bytearray(len(data))
    at = 0
    for channel in range(channels):
        count = len(range(channel, len(data), channels))
        out[channel::channels] = bytes((-total) & 0xFF for total in accumulate(data[at : at + count]))
        at += count
    return bytes(out)


def e8_filter(data: bytes, start: int, e9: bool) -> bytes:
    """Undo the x86 filter: absolute call (and jump) targets back to relative ones.

    ``start`` is the offset of ``data`` in the file.
    """
    out = bytearray(data)
    last = len(data) - 4
    i = 0
    while True:
        j = data.find(b"\xe8", i)
        if e9:
            k = data.find(b"\xe9", i)
            if k >= 0 and (j < 0 or k < j):
                j = k
        if j < 0 or j >= last:
            break
        i = j + 1
        offset = (i + start) % 0x1000000
        addr = int.from_bytes(data[i : i + 4], "little")
        if addr & 0x80000000:
            if not (addr + offset) & 0x80000000:
                out[i : i + 4] = ((addr + 0x1000000) & 0xFFFFFFFF).to_bytes(4, "little")
        elif (addr - 0x1000000) & 0x80000000:
            out[i : i + 4] = ((addr - offset) & 0xFFFFFFFF).to_bytes(4, "little")
        i += 4
    return bytes(out)


def arm_filter(data: bytes, start: int) -> bytes:
    """Undo the ARM filter: absolute BL targets back to relative ones."""
    out = bytearray(data)
    for i in range(0, len(data) - 3, 4):
        if data[i + 3] == 0xEB:
            offset = (int.from_bytes(data[i : i + 3], "little") - (i + start) // 4) & 0xFFFFFF
            out[i : i + 3] = offset.to_bytes(3, "little")
    return bytes(out)


class Rar5Decoder:
    """Streaming decoder of one RAR5 decode run.

    Args:
        files: ``(packed size, unpacked size)`` of each file of the run, in order.
        dict_size: Dictionary size the run was packed with (the largest of its files).
        dict_max: Largest window that may be allocated.

    Raises:
        UnsupportedFormatException: From ``decompress``, for data that cannot be valid, or
            when the window needed is larger than ``dict_max``.
    """


    def __init__(self, files: Sequence[Tuple[int, int]], dict_size: int, dict_max: int = DICT_MAX) -> None:
        self._files = [(int(pack), int(size)) for pack, size in files]
        total = sum(size for _pack, size in self._files)
        self._keep = max(1, min(int(dict_size), total))
        if self._keep > dict_max:
            raise UnsupportedFormatException(f"rar dictionary {self._keep} exceeds dict_max {dict_max}")
        self.unconsumed_tail = b""
        self.unused_data = b""
        self._done = False  # every file of the run was decoded
        self.needs_input = True
        self._in = bytearray()
        self._out = bytearray()
        self._win = bytearray()  # the untransformed output, from run offset ``_base`` on
        self._base = 0
        self._emit = 0  # run offset up to which output was given out
        self._index = -1  # current file
        self._pack_left = 0
        self._file_start = 0  # run offset where the current file starts
        self._file_end = 0
        self._block: Optional[Tuple[int, int, bool]] = None  # (start in _in, size, last)
        self._bits_total = 0
        self._tables_due = False
        self._pos = 0
        self._bitbuf = 0
        self._bitcnt = 0
        self._ld = self._dd = self._ldd = self._rd = _EMPTY
        self._dist = [0, 0, 0, 0]
        self._last_len = 0
        self._filters: List[Tuple[int, int, int, int]] = []  # (run offset, length, type, channels)
        self._filter_end = 0
        self._skip = 0
        self._next_file()


    @property
    def eof(self) -> bool:
        """Whether the run is decoded and all of its output was given out."""
        return self._done and not self._out


    # ----- driver -----
    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        """Take more packed bytes and return up to ``max_length`` unpacked bytes (0: no limit)."""
        if data:
            self._in += data
        self.needs_input = False
        while not self._done and (not max_length or len(self._out) < max_length):
            if not self._step():
                self.needs_input = True
                break
        if max_length and len(self._out) > max_length:
            out = bytes(self._out[:max_length])
            del self._out[:max_length]
        else:
            out = bytes(self._out)
            self._out.clear()
        if self._out:
            self.needs_input = False
        return out


    def _next_file(self) -> None:
        self._flush(final=True)
        self._index += 1
        self._block = None
        self._filters = []
        if self._index >= len(self._files):
            self._done = True
            return
        self._pack_left, size = self._files[self._index]
        self._file_start = self._base + len(self._win)
        self._file_end = self._file_start + size
        self._filter_end = 0
        self._skip = 0


    def _step(self) -> bool:
        """Do one piece of work; ``False`` when more input is needed first."""
        if self._skip:  # packed bytes of a finished file that were not needed
            take = min(self._skip, len(self._in))
            del self._in[:take]
            self._skip -= take
            if self._skip:
                return False
            self._next_file()
            return True
        if self._base + len(self._win) >= self._file_end and self._block is None:
            # Nothing (more) to decode for this file: an empty file, or its last block is done.
            self._skip = self._pack_left
            self._pack_left = 0
            if not self._skip:
                self._next_file()
            return True
        if self._block is None:
            return self._read_block_header()
        start, size, _last = self._block
        avail = min(len(self._in) - start, size)
        if self._tables_due:
            if avail < size and avail < _TABLE_NEED:
                return False
            self._read_tables()
            self._tables_due = False
        return self._decode(avail < size, start + avail)


    def _read_block_header(self) -> bool:
        buf = self._in
        if len(buf) < 3:
            return self._starved(3)
        flags = buf[0]
        count = (flags >> 3 & 7) + 1
        if count > 3:
            raise UnsupportedFormatException("corrupt rar data (block size field)")
        if len(buf) < 2 + count:
            return self._starved(2 + count)
        size = int.from_bytes(buf[2 : 2 + count], "little")
        check = 0x5A ^ flags
        for byte in buf[2 : 2 + count]:
            check ^= byte
        if check != buf[1]:
            raise UnsupportedFormatException("corrupt rar data (block header check byte)")
        header = 2 + count
        if header + size > self._pack_left:
            raise UnsupportedFormatException("corrupt rar data (block runs past the packed data of its file)")
        del buf[:header]
        self._pack_left -= header
        self._block = (0, size, bool(flags & 0x40))
        self._bits_total = (size - 1) * 8 + (flags & 7) + 1 if size else 0
        self._tables_due = bool(flags & 0x80)
        self._pos = 0
        self._bitbuf = 0
        self._bitcnt = 0
        return True


    def _starved(self, need: int) -> bool:
        if self._pack_left < need:
            raise UnsupportedFormatException("corrupt rar data (packed data ends before the last block)")
        return False


    def _end_block(self) -> None:
        _start, size, last = self._block  # type: ignore[misc]
        del self._in[:size]
        self._pack_left -= size
        self._block = None
        written = self._base + len(self._win)
        if last and written < self._file_end:
            raise UnsupportedFormatException(
                f"corrupt rar data (file ends after {written - self._file_start} of "
                f"{self._file_end - self._file_start} bytes)"
            )
        if last:
            self._skip = self._pack_left
            self._pack_left = 0
            if not self._skip:
                self._next_file()


    # ----- bit reading outside the hot loop -----
    def _bits(self, count: int) -> int:
        if self._bitcnt < count:
            chunk = bytes(self._in[self._pos : self._pos + 4])
            if len(chunk) < 4:
                chunk += bytes(4 - len(chunk))
            self._bitbuf = ((self._bitbuf & ((1 << self._bitcnt) - 1)) << 32) | int.from_bytes(chunk, "big")
            self._pos += 4
            self._bitcnt += 32
        self._bitcnt -= count
        return (self._bitbuf >> self._bitcnt) & ((1 << count) - 1)


    def _symbol(self, table: Table) -> int:
        quick, quick_bits, decode_len, decode_pos, symbols, size = table
        if self._bitcnt < 16:
            self._bits(16)  # refills
            self._bitcnt += 16
        field = (self._bitbuf >> (self._bitcnt - 16)) & 0xFFFF
        entry = quick[field >> (16 - quick_bits)]
        if entry:
            self._bitcnt -= entry >> 16
            return entry & 0xFFFF
        bits = 15
        for n in range(quick_bits + 1, 15):
            if field < decode_len[n]:
                bits = n
                break
        self._bitcnt -= bits
        place = decode_pos[bits] + ((field - decode_len[bits - 1]) >> (16 - bits))
        return symbols[place if place < size else 0]


    def _read_tables(self) -> None:
        lengths = []
        while len(lengths) < BC:
            value = self._bits(4)
            if value == 15:
                value = self._bits(4)
                if value == 0:
                    lengths.append(15)
                else:
                    lengths.extend([0] * min(value + 2, BC - len(lengths)))
            else:
                lengths.append(value)
        code = huffman_table(lengths, 7)
        table: List[int] = []
        while len(table) < TABLE_SIZE:
            symbol = self._symbol(code)
            if symbol < 16:
                table.append(symbol)
                continue
            count = 3 + self._bits(3) if symbol in (16, 18) else 11 + self._bits(7)
            count = min(count, TABLE_SIZE - len(table))
            if symbol < 18:
                if not table:
                    raise UnsupportedFormatException("corrupt rar data (Huffman table repeats nothing)")
                table.extend([table[-1]] * count)
            else:
                table.extend([0] * count)
        if (self._pos * 8 - self._bitcnt) > self._bits_total:
            raise UnsupportedFormatException("corrupt rar data (Huffman tables run past their block)")
        self._ld = huffman_table(table[:NC], 10)
        self._dd = huffman_table(table[NC : NC + DC], 7)
        self._ldd = huffman_table(table[NC + DC : NC + DC + LDC], 7)
        self._rd = huffman_table(table[NC + DC + LDC :], 7)


    # ----- symbols -----
    def _decode(self, incomplete: bool, avail_end: int) -> bool:
        """Decode symbols of the current block; ``False`` when it needs more of the block first."""
        buf = self._in
        win = self._win
        base = self._base
        pos, bitbuf, bitcnt = self._pos, self._bitbuf, self._bitcnt
        end_bits = self._bits_total
        safe = avail_end - _SLACK if incomplete else 1 << 62
        stop = min(len(win) + _BATCH, self._file_end - base)
        quick, _qb, decode_len, decode_pos, symbols, size = self._ld
        append = win.append
        progressed = False
        finished = False
        while True:
            if pos * 8 - bitcnt >= end_bits:
                finished = True
                break
            if pos > safe or len(win) >= stop:
                break
            if bitcnt < 16:
                chunk = buf[pos : pos + 4]
                if len(chunk) < 4:
                    chunk = bytes(chunk) + bytes(4 - len(chunk))
                bitbuf = ((bitbuf & ((1 << bitcnt) - 1)) << 32) | int.from_bytes(chunk, "big")
                pos += 4
                bitcnt += 32
            field = (bitbuf >> (bitcnt - 16)) & 0xFFFF
            entry = quick[field >> 6]
            if entry:
                bitcnt -= entry >> 16
                symbol = entry & 0xFFFF
            else:
                bits = 15
                for n in range(11, 15):
                    if field < decode_len[n]:
                        bits = n
                        break
                bitcnt -= bits
                place = decode_pos[bits] + ((field - decode_len[bits - 1]) >> (16 - bits))
                symbol = symbols[place if place < size else 0]
            progressed = True
            if symbol < 256:
                append(symbol)
                continue
            self._pos, self._bitbuf, self._bitcnt = pos, bitbuf, bitcnt
            self._match(symbol)
            pos, bitbuf, bitcnt = self._pos, self._bitbuf, self._bitcnt
        self._pos, self._bitbuf, self._bitcnt = pos, bitbuf, bitcnt
        written = base + len(win)
        if written > self._file_end:
            raise UnsupportedFormatException("corrupt rar data (unpacked data exceeds the declared size)")
        self._flush()
        if finished:
            self._end_block()
            return True
        if written >= self._file_end:
            # The file is complete; what is left of its packed data is not needed.
            self._block = None
            self._in_drop_block()
            return True
        if not progressed and incomplete:
            return False
        return True


    def _in_drop_block(self) -> None:
        self._skip = self._pack_left
        self._pack_left = 0
        if not self._skip:
            self._next_file()


    def _length(self, slot: int) -> int:
        if slot < 8:
            return 2 + slot
        extra = slot // 4 - 1
        return 2 + ((4 | (slot & 3)) << extra) + self._bits(extra)


    def _match(self, symbol: int) -> None:
        dist_cache = self._dist
        if symbol >= 262:
            length = self._length(symbol - 262)
            slot = self._symbol(self._dd)
            if slot < 4:
                dist = 1 + slot
            else:
                extra = slot // 2 - 1
                dist = 1 + ((2 | (slot & 1)) << extra)
                if extra >= 4:
                    if extra > 4:
                        dist += self._bits(extra - 4) << 4
                    dist += self._symbol(self._ldd)
                else:
                    dist += self._bits(extra)
            if dist > 0x100:
                length += 1
                if dist > 0x2000:
                    length += 1
                    if dist > 0x40000:
                        length += 1
            dist_cache.insert(0, dist)
            dist_cache.pop()
            self._last_len = length
        elif symbol == 256:
            self._read_filter()
            return
        elif symbol == 257:
            length = self._last_len
            if not length:
                return
            dist = dist_cache[0]
        else:
            dist = dist_cache.pop(symbol - 258)
            dist_cache.insert(0, dist)
            length = self._length(self._symbol(self._rd))
            self._last_len = length
        win = self._win
        at = len(win) - dist
        if dist <= 0 or at < 0:
            raise UnsupportedFormatException("corrupt rar data (match distance reaches before the window)")
        if dist >= length:
            win += win[at : at + length]
        elif dist == 1:
            win += win[-1:] * length
        else:
            piece = bytes(win[at:])
            win += (piece * (length // dist + 1))[:length]


    def _filter_value(self) -> int:
        value = 0
        for i in range(self._bits(2) + 1):
            value |= self._bits(8) << (i * 8)
        return value


    def _read_filter(self) -> None:
        start = self._filter_value()
        length = self._filter_value()
        kind = self._bits(3)
        channels = self._bits(5) + 1 if kind == FILTER_DELTA else 0
        start += self._base + len(self._win)
        if length < 4 or length > FILTER_MAX or start < self._filter_end:
            raise UnsupportedFormatException("corrupt rar data (invalid filter span)")
        if kind > FILTER_ARM:
            raise UnsupportedFormatException(f"rar filter type {kind} is not supported")
        self._filters.append((start, length, kind, channels))
        self._filter_end = start + length


    # ----- output -----
    def _flush(self, final: bool = False) -> None:
        """Give out what was decoded, holding back the spans that filters still have to change."""
        win, base = self._win, self._base
        written = base + len(win)
        filters = self._filters
        while filters:
            start, length, kind, channels = filters[0]
            if self._emit < start:
                upto = min(written, start)
                self._out += win[self._emit - base : upto - base]
                self._emit = upto
                if upto < start:
                    break
            if written < start + length:
                break
            data = bytes(win[start - base : start + length - base])
            at = start - self._file_start
            if kind == FILTER_DELTA:
                data = delta_filter(data, channels)
            elif kind == FILTER_ARM:
                data = arm_filter(data, at)
            else:
                data = e8_filter(data, at, kind == FILTER_E8E9)
            self._out += data
            self._emit = start + length
            filters.pop(0)
        if not filters or final:  # a filter whose span the file never reached changes nothing
            self._out += win[self._emit - base : written - base]
            self._emit = written
        spare = len(win) - self._keep - (written - self._emit)
        if spare > max(4 << 20, self._keep // 4):
            del win[:spare]
            self._base += spare


def new_decoder(params: Any) -> Rar5Decoder:
    """The decoder of a ``rar-run`` with ``params["version"] == 5``."""
    files = [(f["pack"], f["size"]) for f in params["files"]]
    return Rar5Decoder(files, int(params["dict"]), int(params.get("dict_max", DICT_MAX)))
