"""RAR 2.9 / 3.x decompression (unpack versions 29 and 36) in pure Python.

``Rar3Decoder`` decodes one *decode run*: the packed data of one file, or of a chain of solid
files, concatenated. It has the streaming decoder interface of ``lib/codecs.py`` and is used
through the ``rar-run`` codec. Written from libarchive's reader (BSD) and the public-domain
PPMd var.H code; not from UnRAR.

A packed file is one bit stream (most significant bit first) with no block framing:

```text
table:   (byte aligned) 1 bit: 1 = PPMd block, 0 = LZ block
  LZ:    1 bit: keep the old code lengths (new ones are added to them, modulo 16)
         20 lengths of the length code, 4 bits each (15 then n: n = 0 is 15, else n + 2 zeros)
         404 code lengths written with that code (16, 17: repeat the previous one 3 + 3 bits /
         11 + 7 bits times; 18, 19: zeros): 299 main, 60 offset, 17 low offset, 28 length
  PPMd:  7 bits flags (0x20: model restart, followed by 1 byte memory in MB, minus 1;
         0x40: 1 byte escape symbol); low 5 bits: model order when restarting
main symbol (LZ): < 256 literal; 256 end of file data, or new table; 257 filter;
         258 repeat the last match; 259..262 match at one of the four last offsets;
         263..270 two-byte match at a short offset; >= 271 match
PPMd:    a decoded byte is a literal unless it is the escape symbol; then the next byte says:
         0 new table, 2 end of data, 3 filter, 4 match (3 bytes offset, 1 byte length),
         5 run of the last byte, other: the escape symbol itself as a literal
```

Filters are programs for a virtual machine. As libarchive does, the five standard programs
are recognised by length and CRC-32 and run natively (delta, x86 E8, x86 E8/E9, RGB, audio);
any other program makes the run unsupported. Filters named inside PPMd blocks are not supported.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

from .ppmd7 import PpmdError
from .rar5 import DICT_MAX, delta_filter, huffman_table

MAIN, OFFSET, LOW, LENGTH, PRE = 299, 60, 17, 28, 20
TABLE_SIZE = MAIN + OFFSET + LOW + LENGTH
LENGTH_BASES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224)
LENGTH_BITS = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5)
OFFSET_BASES = (
    0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072,
    4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608,
    262144, 327680, 393216, 458752, 524288, 589824, 655360, 720896, 786432, 851968, 917504, 983040,
    1048576, 1310720, 1572864, 1835008, 2097152, 2359296, 2621440, 2883584, 3145728, 3407872, 3670016, 3932160,
)  # fmt: skip
OFFSET_BITS = (
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
)  # fmt: skip
SHORT_BASES = (0, 4, 8, 16, 32, 64, 128, 192)
SHORT_BITS = (2, 2, 3, 4, 5, 6, 6, 6)
WINDOW_MIN = (4 << 20) + (1 << 19)  # the longest offset the format can write, rounded up

# Standard filter programs: (length << 32 | CRC-32 of the program) -> name.
PROGRAMS = {0x1D0E06077D: "delta", 0x35AD576887: "e8", 0x393CD7E57E: "e8e9", 0x951C2C5DC8: "rgb", 0xD8BC85E701: "audio"}
VM_WORK = 0x3C000
VM_GLOBAL_USER = 0x2000 - 0x40

_BATCH = 64 << 10
_SLACK = 16  # bytes that must be buffered past the read position before a symbol is decoded
_TABLE_NEED = 2048  # bytes that must be buffered before a table is read
_PPMD_SLACK = 64


def _corrupt(what: str) -> UnsupportedFormatException:
    return UnsupportedFormatException(f"corrupt rar data ({what})")


class _Bits:
    """Bit reader over the bytes of a filter description."""


    def __init__(self, data: bytes) -> None:
        self.value = int.from_bytes(data, "big")
        self.left = len(data) * 8
        self.short = False


    def bits(self, count: int) -> int:
        if count > self.left:
            self.short = True
            self.left = 0
            return 0
        self.left -= count
        return (self.value >> self.left) & ((1 << count) - 1)


    def number(self) -> int:
        kind = self.bits(2)
        if kind == 0:
            return self.bits(4)
        if kind == 1:
            value = self.bits(8)
            return value if value >= 16 else 0xFFFFFF00 | value << 4 | self.bits(4)
        return self.bits(16 if kind == 2 else 32)


def e8_filter(data: bytes, pos: int, e9: bool) -> bytes:
    """Undo the RAR3 x86 filter; ``pos`` is the offset of ``data`` in the file."""
    out = bytearray(data)
    last = len(data) - 5
    i = 0
    while True:
        j = data.find(b"\xe8", i)
        if e9:
            k = data.find(b"\xe9", i)
            if k >= 0 and (j < 0 or k < j):
                j = k
        if j < 0 or j > last:
            break
        current = (pos + j + 1) & 0xFFFFFFFF
        addr = int.from_bytes(data[j + 1 : j + 5], "little")
        if addr & 0x80000000:
            if current >= 0x100000000 - addr:
                out[j + 1 : j + 5] = ((addr + 0x1000000) & 0xFFFFFFFF).to_bytes(4, "little")
        elif addr < 0x1000000:
            out[j + 1 : j + 5] = ((addr - current) & 0xFFFFFFFF).to_bytes(4, "little")
        i = j + 5
    return bytes(out)


def rgb_filter(data: bytes, stride: int, byte_offset: int) -> bytes:
    """Undo the RGB filter: each channel predicted from the pixel to the left and the row above."""
    length = len(data)
    if stride > length or length < 3 or byte_offset > 2:
        raise _corrupt("rgb filter parameters")
    dst = bytearray(length)
    src = 0
    for channel in range(3):
        byte = 0
        prev = channel - stride
        for j in range(channel, length, 3):
            if prev >= 0:
                upper, upper_left = dst[prev + 3] if prev + 3 < length else 0, dst[prev]
                delta1 = abs(upper - upper_left)
                delta2 = abs(byte - upper_left)
                delta3 = abs(upper - upper_left + byte - upper_left)
                if delta1 > delta2 or delta1 > delta3:
                    byte = upper if delta2 <= delta3 else upper_left
            byte = (byte - data[src]) & 0xFF
            src += 1
            dst[j] = byte
            prev += 3
    for i in range(byte_offset, length - 2, 3):
        green = dst[i + 1]
        dst[i] = (dst[i] + green) & 0xFF
        dst[i + 2] = (dst[i + 2] + green) & 0xFF
    return bytes(dst)


def _int8(value: int) -> int:
    value &= 0xFF
    return value - 256 if value & 0x80 else value


def audio_filter(data: bytes, channels: int) -> bytes:
    """Undo the audio filter: per channel, an adaptive linear prediction from the last three deltas."""
    length = len(data)
    dst = bytearray(length)
    src = 0
    for channel in range(channels):
        d0 = d1 = d2 = 0
        w0 = w1 = w2 = 0
        last_delta = last_byte = count = 0
        error = [0] * 7
        for j in range(channel, length, channels):
            delta = _int8(data[src])
            src += 1
            d2 = d1
            d1 = last_delta - d0
            d0 = last_delta
            predicted = ((8 * last_byte + w0 * d0 + w1 * d1 + w2 * d2) >> 3) & 0xFF
            byte = (predicted - delta) & 0xFF
            scaled = delta * 8
            error[0] += abs(scaled)
            error[1] += abs(scaled - d0)
            error[2] += abs(scaled + d0)
            error[3] += abs(scaled - d1)
            error[4] += abs(scaled + d1)
            error[5] += abs(scaled - d2)
            error[6] += abs(scaled + d2)
            last_delta = _int8(byte - last_byte)
            dst[j] = last_byte = byte
            if not count & 0x1F:
                best = error.index(min(error))
                error = [0] * 7
                if best == 1 and w0 >= -16:
                    w0 -= 1
                elif best == 2 and w0 < 16:
                    w0 += 1
                elif best == 3 and w1 >= -16:
                    w1 -= 1
                elif best == 4 and w1 < 16:
                    w1 += 1
                elif best == 5 and w2 >= -16:
                    w2 -= 1
                elif best == 6 and w2 < 16:
                    w2 += 1
            count += 1
    return bytes(dst)


class _Starved(Exception):
    """More packed bytes are needed before the current item can be read."""


class Rar3Decoder:
    """Streaming decoder of one RAR 2.9/3.x decode run.

    Args:
        files: ``(packed size, unpacked size)`` of each file of the run, in order.
        dict_size: Dictionary size from the file headers.
        dict_max: Largest window, and largest PPMd model memory, that may be allocated.
    """


    def __init__(self, files: Sequence[Tuple[int, int]], dict_size: int, dict_max: int = DICT_MAX) -> None:
        self._files = [(int(pack), int(size)) for pack, size in files]
        total = sum(size for _pack, size in self._files)
        self._keep = max(1, min(max(int(dict_size), WINDOW_MIN), total))
        self._dict_max = dict_max
        if self._keep > dict_max:
            raise UnsupportedFormatException(f"rar dictionary {self._keep} exceeds dict_max {dict_max}")
        self.unconsumed_tail = b""
        self.unused_data = b""
        self.needs_input = True
        self._done = False
        self._pending = bytearray()  # input not yet given to a file
        self._data = bytearray()  # the packed bytes of the current file received so far
        self._out = bytearray()
        self._win = bytearray()
        self._base = 0
        self._emit = 0
        self._index = -1
        self._pack = 0
        self._file_start = 0
        self._file_end = 0
        self._pos = 0
        self._bitbuf = 0
        self._bitcnt = 0
        self._new_table = True
        self._ppmd_block = False
        self._lengths = [0] * TABLE_SIZE
        empty = huffman_table([0], 7)
        self._mc = self._oc = self._lc = self._rc = empty
        self._old = [0, 0, 0, 0]
        self._last_offset = 0
        self._last_length = 0
        self._last_low = 0
        self._low_repeats = 0
        self._programs: List[Dict[str, Any]] = []
        self._last_program = 0
        self._filters: List[Tuple[int, int, Dict[str, Any], List[int]]] = []  # (run offset, length, program, registers)
        self._ppmd: Any = None
        self._ppmd_escape = 2
        self._ended = False  # the end-of-data mark of the current file was read
        self._next_file()


    @property
    def eof(self) -> bool:
        """Whether the run is decoded and all of its output was given out."""
        return self._done and not self._out


    # ----- driver -----
    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        """Take more packed bytes and return up to ``max_length`` unpacked bytes (0: no limit)."""
        if data:
            self._pending += data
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
        if self._index >= len(self._files):
            self._done = True
            return
        self._pack, size = self._files[self._index]
        self._data = bytearray()
        self._file_start = self._base + len(self._win)
        self._file_end = self._file_start + size
        self._pos = self._bitbuf = self._bitcnt = 0
        self._ended = False
        if self._ppmd_block:
            self._new_table = True  # a PPMd block cannot run on into the next file's bytes


    def _step(self) -> bool:
        need = self._pack - len(self._data)
        if need and self._pending:
            self._data += self._pending[:need]
            del self._pending[:need]
            need = self._pack - len(self._data)
        written = self._base + len(self._win)
        if written >= self._file_end or self._ended:
            if written < self._file_end:
                raise _corrupt(
                    f"file ends after {written - self._file_start} of {self._file_end - self._file_start} bytes"
                )
            if need:
                return False  # the rest of this file's packed bytes has to pass before the next file starts
            if not self._ended:
                self._read_end_mark()
            self._next_file()
            return True
        complete = not need
        state = (self._pos, self._bitbuf, self._bitcnt)
        try:
            if self._new_table:
                if not complete and len(self._data) - self._pos < _TABLE_NEED:
                    return False
                self._read_table()
                return True
            if self._ppmd_block:
                return self._decode_ppmd(complete)
            return self._decode(complete)
        except _Starved:
            if complete:
                raise _corrupt("packed data ends inside an item") from None
            self._pos, self._bitbuf, self._bitcnt = state
            return False


    def _read_end_mark(self) -> None:
        """Read the end-of-file symbol that follows the last byte of a file, if it is there.

        It says whether the next file of a solid chain starts with new tables.
        """
        if self._ppmd_block or self._new_table:
            return
        state = (self._pos, self._bitbuf, self._bitcnt)
        total = len(self._data) * 8
        if self._pos * 8 - self._bitcnt + 2 <= total and self._symbol(self._mc) == 256 and not self._bits(1):
            flag = self._bits(1)
            if self._pos * 8 - self._bitcnt <= total:
                self._new_table = bool(flag)
                return
        self._pos, self._bitbuf, self._bitcnt = state


    # ----- bit reading outside the hot loop -----
    def _bits(self, count: int) -> int:
        if self._bitcnt < count:
            chunk = bytes(self._data[self._pos : self._pos + 4])
            if len(chunk) < 4:
                chunk += bytes(4 - len(chunk))
            self._bitbuf = ((self._bitbuf & ((1 << (self._bitcnt + 64)) - 1)) << 32) | int.from_bytes(chunk, "big")
            self._pos += 4
            self._bitcnt += 32
        self._bitcnt -= count
        return (self._bitbuf >> self._bitcnt) & ((1 << count) - 1)


    def _check(self) -> None:
        """Fail when bits were read past the end of the packed bytes received so far."""
        if self._pos * 8 - self._bitcnt > len(self._data) * 8:
            raise _Starved()


    def _symbol(self, table: Any) -> int:
        quick, quick_bits, decode_len, decode_pos, symbols, size = table
        if self._bitcnt < 16:
            self._bits(16)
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


    def _read_table(self) -> None:
        self._bitcnt -= self._bitcnt % 8  # to the next byte
        if self._bits(1):
            self._read_ppmd_header()
            return
        self._ppmd_block = False
        self._last_low = 0
        self._low_repeats = 0
        lengths = list(self._lengths) if self._bits(1) else [0] * TABLE_SIZE
        pre: List[int] = []
        while len(pre) < PRE:
            value = self._bits(4)
            if value == 15:
                zeros = self._bits(4)
                if zeros:
                    pre.extend([0] * min(zeros + 2, PRE - len(pre)))
                    continue
            pre.append(value)
        code = huffman_table(pre, 7)
        i = 0
        while i < TABLE_SIZE:
            symbol = self._symbol(code)
            if symbol < 16:
                lengths[i] = (lengths[i] + symbol) & 0xF
                i += 1
                continue
            count = 3 + self._bits(3) if symbol in (16, 18) else 11 + self._bits(7)
            count = min(count, TABLE_SIZE - i)
            if symbol < 18:
                if i == 0:
                    raise _corrupt("Huffman table repeats nothing")
                lengths[i : i + count] = [lengths[i - 1]] * count
            else:
                lengths[i : i + count] = [0] * count
            i += count
        self._check()
        self._lengths = lengths
        self._mc = huffman_table(lengths[:MAIN], 10)
        self._oc = huffman_table(lengths[MAIN : MAIN + OFFSET], 7)
        self._lc = huffman_table(lengths[MAIN + OFFSET : MAIN + OFFSET + LOW], 7)
        self._rc = huffman_table(lengths[MAIN + OFFSET + LOW :], 7)
        self._new_table = False


    # ----- LZ symbols -----
    def _decode(self, complete: bool) -> bool:
        data = self._data
        win = self._win
        pos, bitbuf, bitcnt = self._pos, self._bitbuf, self._bitcnt
        safe = (1 << 62) if complete else len(data) - _SLACK
        stop = min(len(win) + _BATCH, self._file_end - self._base)
        quick, _qb, decode_len, decode_pos, symbols, size = self._mc
        append = win.append
        progressed = False
        while len(win) < stop and pos <= safe:
            if bitcnt < 16:
                chunk = data[pos : pos + 4]
                if len(chunk) < 4:
                    chunk = bytes(chunk) + bytes(4 - len(chunk))
                bitbuf = ((bitbuf & ((1 << (bitcnt + 64)) - 1)) << 32) | int.from_bytes(chunk, "big")
                pos += 4
                bitcnt += 32
            field = (bitbuf >> (bitcnt - 16)) & 0xFFFF
            entry = quick[field >> 6]
            if entry:
                used = entry >> 16
                symbol = entry & 0xFFFF
            else:
                used = 15
                for n in range(11, 15):
                    if field < decode_len[n]:
                        used = n
                        break
                place = decode_pos[used] + ((field - decode_len[used - 1]) >> (16 - used))
                symbol = symbols[place if place < size else 0]
            bitcnt -= used
            if symbol < 256:
                append(symbol)
                progressed = True
                continue
            self._pos, self._bitbuf, self._bitcnt = pos, bitbuf, bitcnt
            again = self._special(symbol, used, complete)
            pos, bitbuf, bitcnt = self._pos, self._bitbuf, self._bitcnt
            if complete and pos * 8 - bitcnt > len(data) * 8:  # zeros behind the end: not every symbol writes something
                break
            if again is None:  # not enough packed bytes yet for this item: it was put back
                break
            progressed = True
            if not again:  # the table changed, or the file's data ended
                break
            quick, _qb, decode_len, decode_pos, symbols, size = self._mc
        self._pos, self._bitbuf, self._bitcnt = pos, bitbuf, bitcnt
        if complete and pos * 8 - bitcnt > len(data) * 8:
            raise _corrupt("packed data ends before the unpacked size is reached")
        if self._base + len(win) > self._file_end:
            raise _corrupt("unpacked data exceeds the declared size")
        self._flush()
        return progressed


    def _special(self, symbol: int, used: int, complete: bool) -> Optional[bool]:
        """A main symbol above 255. ``True`` to go on, ``False`` to leave the loop, ``None`` when put back."""
        old = self._old
        if symbol == 256:
            if self._bits(1):
                self._new_table = True  # a new table, in the same file
                return False
            self._new_table = bool(self._bits(1))
            if self._base + len(self._win) >= self._file_end:
                self._ended = True
            return False
        if symbol == 257:
            return self._read_filter(used, complete)
        if symbol == 258:
            if not self._last_length:
                return True
            offset, length = self._last_offset, self._last_length
        elif symbol <= 262:
            offset = old.pop(symbol - 259)
            old.insert(0, offset)
            slot = self._symbol(self._rc)
            if slot >= len(LENGTH_BASES):
                raise _corrupt("length symbol")
            length = LENGTH_BASES[slot] + 2
            if LENGTH_BITS[slot]:
                length += self._bits(LENGTH_BITS[slot])
        elif symbol <= 270:
            offset = SHORT_BASES[symbol - 263] + 1 + self._bits(SHORT_BITS[symbol - 263])
            length = 2
            old.insert(0, offset)
            old.pop()
        else:
            slot = symbol - 271
            if slot >= len(LENGTH_BASES):
                raise _corrupt("length symbol")
            length = LENGTH_BASES[slot] + 3
            if LENGTH_BITS[slot]:
                length += self._bits(LENGTH_BITS[slot])
            slot = self._symbol(self._oc)
            if slot >= len(OFFSET_BASES):
                raise _corrupt("offset symbol")
            offset = OFFSET_BASES[slot] + 1
            extra = OFFSET_BITS[slot]
            if extra:
                if slot > 9:
                    if extra > 4:
                        offset += self._bits(extra - 4) << 4
                    if self._low_repeats > 0:
                        self._low_repeats -= 1
                        offset += self._last_low
                    else:
                        low = self._symbol(self._lc)
                        if low == 16:
                            self._low_repeats = 15
                            offset += self._last_low
                        else:
                            offset += low
                            self._last_low = low
                else:
                    offset += self._bits(extra)
            if offset >= 0x40000:
                length += 1
            if offset >= 0x2000:
                length += 1
            old.insert(0, offset)
            old.pop()
        self._last_offset, self._last_length = offset, length
        self._copy(offset, length)
        return True


    def _copy(self, offset: int, length: int) -> None:
        win = self._win
        at = len(win) - offset
        if offset <= 0 or at < 0:
            raise _corrupt("match offset reaches before the window")
        if offset >= length:
            win += win[at : at + length]
        elif offset == 1:
            win += win[-1:] * length
        else:
            piece = bytes(win[at:])
            win += (piece * (length // offset + 1))[:length]


    # ----- filters -----
    def _read_filter(self, used: int, complete: bool) -> Optional[bool]:
        start_bits = self._pos * 8 - self._bitcnt - used
        flags = self._bits(8)
        length = (flags & 7) + 1
        if length == 7:
            length = self._bits(8) + 7
        elif length == 8:
            length = self._bits(16)
        if not complete and len(self._data) - self._pos < length + 8:
            self._bitcnt += self._pos * 8 - self._bitcnt - start_bits  # put the item back
            return None
        code = bytes(self._bits(8) for _ in range(length))
        self._check()
        self._add_filter(code, flags)
        return True


    def _add_filter(self, code: bytes, flags: int) -> None:
        br = _Bits(code)
        programs = self._programs
        count = len(programs)
        if flags & 0x80:
            number = br.number()
            if number == 0:
                self._filters = []
                self._programs = programs = []
            else:
                number -= 1
            if number > count:
                raise _corrupt("filter program number")
            self._last_program = number
        else:
            number = self._last_program
        program = programs[number] if number < len(programs) else None
        if program is not None:
            program["usage"] += 1
        start = br.number() + self._base + len(self._win)
        if flags & 0x40:
            start += 258
        if flags & 0x20:
            length = br.number()
        else:
            length = program["length"] if program is not None else 0
        registers = [0, 0, 0, VM_WORK, length, program["usage"] if program is not None else 0, 0, 0x40000]
        if flags & 0x10:
            mask = br.bits(7)
            for i in range(7):
                if mask & (1 << i):
                    registers[i] = br.number()
        if program is None:
            size = br.number()
            if size == 0 or size > 0x10000:
                raise _corrupt("filter program size")
            body = bytes(br.bits(8) for _ in range(size))
            check = 0
            for byte in body[1:]:
                check ^= byte
            if check != body[0]:
                raise _corrupt("filter program check byte")
            program = {"fingerprint": size << 32 | zlib.crc32(body), "usage": 0, "length": 0}
            programs.append(program)
        program["length"] = length
        if flags & 0x08:
            size = br.number()
            if size > VM_GLOBAL_USER:
                raise _corrupt("filter global data size")
            for _ in range(size):
                br.bits(8)
        if br.short:
            raise _corrupt("filter description is cut short")
        if length > VM_WORK:
            raise _corrupt("filter span is longer than the filter memory")
        if self._filters:
            last_start, last_length = self._filters[-1][0], self._filters[-1][1]
            if not (start >= last_start + last_length or (start == last_start and length == last_length)):
                raise _corrupt("filter spans overlap")
        elif start < self._emit:
            raise _corrupt("filter span starts in data already given out")
        self._filters.append((start, length, program, registers))


    def _run_filter(self, data: bytes, at: int, program: Dict[str, Any], registers: List[int]) -> bytes:
        name = PROGRAMS.get(program["fingerprint"])
        if name is None:
            raise UnsupportedFormatException(
                f"rar filter program {program['fingerprint']:#x} is not one of the standard filters ({', '.join(PROGRAMS.values())})"
            )
        if name in ("delta", "audio"):
            channels = registers[0]
            if not 0 < channels <= 128 or len(data) > VM_WORK // 2:
                raise _corrupt(f"{name} filter parameters")
            return delta_filter(data, channels) if name == "delta" else audio_filter(data, channels)
        if name == "rgb":
            if len(data) > VM_WORK // 2:
                raise _corrupt("rgb filter parameters")
            return rgb_filter(data, registers[0], registers[1])
        if len(data) <= 4:
            raise _corrupt("x86 filter span")
        return e8_filter(data, at, name == "e8e9")


    # ----- output -----
    def _flush(self, final: bool = False) -> None:
        win, base = self._win, self._base
        written = base + len(win)
        filters = self._filters
        while filters:
            start, length, program, registers = filters[0]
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
            data = self._run_filter(data, at, program, registers)
            filters.pop(0)
            while filters and filters[0][0] == start and filters[0][1] == len(data):  # filters stacked on one span
                _s, _n, program, registers = filters.pop(0)
                data = self._run_filter(data, at, program, registers)
            self._out += data
            self._emit = start + length
        if not filters or (final and self._index + 1 >= len(self._files)):
            self._out += win[self._emit - base : written - base]
            self._emit = written
        spare = len(win) - self._keep - (written - self._emit)
        if spare > max(4 << 20, self._keep // 4):
            del win[:spare]
            self._base += spare


    # ----- PPMd blocks -----
    def _read_ppmd_header(self) -> None:
        from .ppmd7 import Ppmd7, RangeDecoder

        flags = self._bits(7)
        memory = 0
        if flags & 0x20:
            memory = (self._bits(8) + 1) << 20
        escape = self._bits(8) if flags & 0x40 else None
        self._check()
        if self._pos - self._bitcnt // 8 + 4 > len(self._data):
            raise _Starved()
        if flags & 0x20:
            order = (flags & 0x1F) + 1
            if order > 16:
                order = 16 + (order - 16) * 3
            if order == 1:
                raise _corrupt("PPMd model order")
            if memory > self._dict_max:
                raise UnsupportedFormatException(f"rar PPMd model memory {memory} exceeds dict_max {self._dict_max}")
        if self._ppmd is None:
            self._ppmd = Ppmd7()
        if escape is not None:
            # As libarchive does: the escape byte also becomes the model's initial escape estimate.
            self._ppmd.init_esc = escape
        self._ppmd_escape = 2 if escape is None else escape
        if flags & 0x20:
            from thirdparty.pparse.lib.memory import admit

            admit(memory, "rar PPMd model")
            self._ppmd.restart(memory, order)
        elif not self._ppmd.size:
            raise _corrupt("PPMd block without a model")
        # The range decoder reads whole bytes from here on.
        self._pos -= self._bitcnt // 8
        self._bitbuf = self._bitcnt = 0
        try:
            self._range = RangeDecoder(self._data, self._pos)
        except PpmdError as e:
            raise _corrupt(f"PPMd: {e}") from None
        self._ppmd_block = True
        self._new_table = False


    def _ppmd_item(self, decode: Any, rc: Any, escape: int) -> Optional[int]:
        """One PPMd item: a literal byte; ``None`` after a match; -1 when the block or the data ended."""
        symbol = decode(rc)
        if symbol < 0:
            raise ValueError("bad symbol")
        if symbol != escape:
            return symbol
        code = decode(rc)
        if code == 0:
            self._new_table = True
            return -1
        if code == 2:
            self._ended = True
            return -1
        if code == 3:
            raise UnsupportedFormatException("rar filter inside a PPMd block is not supported")
        if code == 4:
            offset = 0
            for shift in (16, 8, 0):
                offset |= decode(rc) << shift
            length = decode(rc)
            if length < 0:
                raise ValueError("bad symbol")
            self._copy(offset + 2, length + 32)
            return None
        if code == 5:
            length = decode(rc)
            if length < 0:
                raise ValueError("bad symbol")
            self._copy(1, length + 4)
            return None
        if code < 0:
            raise ValueError("bad symbol")
        return symbol


    def _decode_ppmd(self, complete: bool) -> bool:
        ppmd, rc = self._ppmd, self._range
        win = self._win
        data = self._data
        escape = self._ppmd_escape
        stop = min(len(win) + _BATCH, self._file_end - self._base)
        safe = (1 << 62) if complete else len(data) - _PPMD_SLACK
        decode = ppmd.decode_symbol
        append = win.append
        progressed = False
        leave = False
        while len(win) < stop and rc.pos <= safe:
            try:
                symbol = self._ppmd_item(decode, rc, escape)
            except (IndexError, ZeroDivisionError, ValueError, OverflowError, struct.error, PpmdError) as e:
                raise _corrupt(f"PPMd data: {type(e).__name__}") from None
            if symbol is None:
                progressed = True
                continue
            if symbol < 0:
                leave = True
                progressed = True
                break
            append(symbol)
            progressed = True
        if complete and rc.pos > len(data) + 8:
            raise _corrupt("packed data ends before the unpacked size is reached")
        if leave:
            self._pos = rc.pos
            self._bitbuf = self._bitcnt = 0
            self._ppmd_block = not self._new_table and self._ppmd_block
            if self._ended and self._base + len(win) < self._file_end:
                raise _corrupt("PPMd data ends before the unpacked size is reached")
        if self._base + len(win) > self._file_end:
            raise _corrupt("unpacked data exceeds the declared size")
        self._flush()
        return progressed


def new_decoder(params: Any) -> Rar3Decoder:
    """The decoder of a ``rar-run`` with ``params["version"] == 3``."""
    files = [(f["pack"], f["size"]) for f in params["files"]]
    return Rar3Decoder(files, int(params["dict"]), int(params.get("dict_max", DICT_MAX)))
