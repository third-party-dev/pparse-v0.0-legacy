"""Packed data for RAR test archives: small encoders for the RAR5 and RAR 2.9/3.x algorithms.

These are test writers, not compressors: a greedy match finder, one Huffman table set per
block, and only the symbols the decoders have to be shown. They follow the same documents as
the decoders (``codecs/rar/rar5.py``, ``codecs/rar/rar3.py``, ``codecs/rar/ppmd7.py``), so on their own they could
share a misreading with them; the archives they produce were therefore checked at development
time with ``unar`` (an independent implementation), see TASK-1.

``pack5`` / ``pack3`` take a token list (``tokens(data)`` makes one) and return the packed
bytes of one file. ``Lz`` carries the encoder state from one file of a solid chain to the next.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from thirdparty.pparse.codecs.rar import ppmd7, rar3, rar5

Token = Tuple[Any, ...]  # ("lit", byte) | ("match", length, distance) | ("filter", ...)


class BitWriter:
    """Bits, most significant first."""


    def __init__(self) -> None:
        self.value = 0
        self.count = 0


    def put(self, value: int, bits: int) -> None:
        if bits:
            self.value = (self.value << bits) | (value & ((1 << bits) - 1))
            self.count += bits


    def align(self) -> None:
        self.put(0, -self.count % 8)


    def bytes(self) -> bytes:
        pad = -self.count % 8
        return ((self.value << pad).to_bytes((self.count + pad) // 8, "big")) if self.count else b""


def code_lengths(freqs: Sequence[int], limit: int = 15) -> List[int]:
    """Huffman code lengths for ``freqs`` (0 for unused symbols); flat lengths if the tree is too deep."""
    used = [i for i, f in enumerate(freqs) if f]
    lengths = [0] * len(freqs)
    if not used:
        return lengths
    if len(used) == 1:
        lengths[used[0]] = 1
        return lengths
    heap: List[Tuple[int, int, List[int]]] = [(freqs[i], i, [i]) for i in used]
    heapq.heapify(heap)
    while len(heap) > 1:
        fa, ia, a = heapq.heappop(heap)
        fb, ib, b = heapq.heappop(heap)
        for i in a + b:
            lengths[i] += 1
        heapq.heappush(heap, (fa + fb, min(ia, ib), a + b))
    if max(lengths) > limit:
        flat = max(1, (len(used) - 1).bit_length())
        lengths = [flat if f else 0 for f in freqs]
    return lengths


def codes(lengths: Sequence[int]) -> Dict[int, Tuple[int, int]]:
    """``{symbol: (code, length)}`` of the canonical code the decoders build from ``lengths``."""
    out: Dict[int, Tuple[int, int]] = {}
    code = 0
    for length in range(1, 16):
        for symbol, n in enumerate(lengths):
            if n == length:
                out[symbol] = (code, length)
                code += 1
        code <<= 1
    return out


def tokens(data: bytes, min_match: int = 8, max_match: int = 255, window: int = 1 << 20) -> List[Token]:
    """A greedy LZ77 parse of ``data``: literals and ``("match", length, distance)``."""
    out: List[Token] = []
    seen: Dict[bytes, int] = {}
    i, n = 0, len(data)
    while i < n:
        key = data[i : i + 4]
        at = seen.get(key) if len(key) == 4 else None
        length = 0
        if at is not None and i - at <= window:
            while length < max_match and i + length < n and data[at + length] == data[i + length]:
                length += 1
        if length >= min_match:
            out.append(("match", length, i - at))
            for j in range(i, min(i + length, n - 3)):
                seen[data[j : j + 4]] = j
            i += length
        else:
            if len(key) == 4:
                seen[key] = i
            out.append(("lit", data[i]))
            i += 1
    return out


def _zero_runs(lengths: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Code lengths as length-code items ``(symbol, extra value, extra bits)``: values, repeats and zero runs."""
    items: List[Tuple[int, int, int]] = []
    i = 0
    while i < len(lengths):
        value = lengths[i]
        run = 1
        while i + run < len(lengths) and lengths[i + run] == value:
            run += 1
        if value == 0 and run >= 3:
            take = min(run, 138)
            items.append((18, take - 3, 3) if take <= 10 else (19, take - 11, 7))
        elif run >= 4 and i + 1 < len(lengths):
            items.append((value, 0, 0))
            take = min(run - 1, 138)
            items.append((16, take - 3, 3) if take <= 10 else (17, take - 11, 7))
            take += 1
        else:
            items.append((value, 0, 0))
            take = 1
        i += take
    return items


def _write_tables(bw: BitWriter, lengths: Sequence[int], runs: bool = True) -> None:
    """The table header both generations share: 20 nibbles of the length code, then the lengths."""
    items = _zero_runs(lengths) if runs else [(n, 0, 0) for n in lengths]
    freqs = [0] * 20
    for symbol, _value, _bits in items:
        freqs[symbol] += 1
    pre = code_lengths(freqs, 15)
    for n in pre:
        bw.put(n, 4)
        if n == 15:
            bw.put(0, 4)
    table = codes(pre)
    for symbol, value, bits in items:
        bw.put(*table[symbol])
        bw.put(value, bits)


# ----- RAR5 -----


def _length_slot5(length: int) -> Tuple[int, int, int]:
    n = length - 2
    if n < 8:
        return n, 0, 0
    bits = n.bit_length() - 3
    return (bits + 1) * 4 + ((n >> bits) & 3), n & ((1 << bits) - 1), bits


class Lz:
    """Encoder state that a solid chain carries from one file to the next."""


    def __init__(self) -> None:
        self.dist = [0, 0, 0, 0]
        self.last_len = 0
        self.old = [0, 0, 0, 0]
        self.last = (0, 0)


def _ops5(toks: Iterable[Token], state: Lz) -> List[Tuple[str, int, int, int]]:
    """Tokens as ``(table, symbol, extra value, extra bits)``; table ``"raw"`` is plain bits."""
    ops: List[Tuple[str, int, int, int]] = []
    for tok in toks:
        if tok[0] == "lit":
            ops.append(("main", tok[1], 0, 0))
        elif tok[0] == "filter":
            _name, start, length, kind, channels = tok
            ops.append(("main", 256, 0, 0))
            for value in (start, length):
                count = max(1, (value.bit_length() + 7) // 8)
                ops.append(("raw", 0, count - 1, 2))
                for i in range(count):
                    ops.append(("raw", 0, (value >> (8 * i)) & 0xFF, 8))
            ops.append(("raw", 0, kind, 3))
            if kind == rar5.FILTER_DELTA:
                ops.append(("raw", 0, channels - 1, 5))
        else:
            _name, length, dist = tok
            cache = state.dist
            if dist == cache[0] and length == state.last_len:
                ops.append(("main", 257, 0, 0))
                continue
            if dist in cache:
                index = cache.index(dist)
                cache.insert(0, cache.pop(index))
                ops.append(("main", 258 + index, 0, 0))
                slot, value, bits = _length_slot5(length)
                ops.append(("rep", slot, value, bits))
                state.last_len = length
                continue
            coded = length - (dist > 0x100) - (dist > 0x2000) - (dist > 0x40000)
            slot, value, bits = _length_slot5(coded)
            ops.append(("main", 262 + slot, value, bits))
            d = dist - 1
            if d < 4:
                ops.append(("dist", d, 0, 0))
            else:
                dbits = d.bit_length() - 2
                dslot = (dbits + 1) * 2 + ((d >> dbits) & 1)
                extra = d & ((1 << dbits) - 1)
                if dbits >= 4:
                    ops.append(("dist", dslot, extra >> 4, dbits - 4))
                    ops.append(("low", extra & 15, 0, 0))
                else:
                    ops.append(("dist", dslot, extra, dbits))
            cache.insert(0, dist)
            cache.pop()
            state.last_len = length
    return ops


_SIZES5 = {"main": rar5.NC, "dist": rar5.DC, "low": rar5.LDC, "rep": rar5.RC}


def pack5(
    toks: Sequence[Token], state: Optional[Lz] = None, blocks: int = 1, reuse_tables: bool = False
) -> bytes:
    """The RAR5 packed data of one file.

    Args:
        toks: The file as tokens.
        state: Solid state (the caller keeps it across the files of a chain).
        blocks: Number of compressed blocks to spread the tokens over.
        reuse_tables: Write tables in the first block only (they then cover every symbol of the file).
    """
    state = state or Lz()
    toks = list(toks)
    step = max(1, -(-len(toks) // blocks))
    chunks = [toks[i : i + step] for i in range(0, len(toks), step)] or [[]]
    all_ops = [_ops5(chunk, state) for chunk in chunks]
    out = bytearray()
    shared: Optional[Dict[str, Dict[int, Tuple[int, int]]]] = None
    for number, ops in enumerate(all_ops):
        bw = BitWriter()
        with_tables = not (reuse_tables and number)
        if with_tables:
            counted = [op for group in all_ops for op in group] if reuse_tables else ops
            lengths: List[int] = []
            tables = {}
            for name in ("main", "dist", "low", "rep"):
                freqs = [0] * _SIZES5[name]
                for table, symbol, _value, _bits in counted:
                    if table == name:
                        freqs[symbol] += 1
                part = code_lengths(freqs)
                lengths += part
                tables[name] = codes(part)
            _write_tables(bw, lengths)
            shared = tables
        assert shared is not None
        for table, symbol, value, bits in ops:
            if table != "raw":
                bw.put(*shared[table][symbol])
            bw.put(value, bits)
        data = bw.bytes()
        last_bits = bw.count % 8 or 8
        size = len(data)
        count = max(1, (size.bit_length() + 7) // 8)
        flags = (last_bits - 1) | ((count - 1) << 3) | (0x40 if number == len(all_ops) - 1 else 0) | (0x80 if with_tables else 0)
        size_bytes = size.to_bytes(count, "little")
        check = 0x5A ^ flags
        for byte in size_bytes:
            check ^= byte
        out += bytes([flags, check]) + size_bytes + data
    return bytes(out)


def delta_encode(data: bytes, channels: int) -> bytes:
    """The forward delta filter (what ``rar5.delta_filter`` undoes)."""
    out = bytearray()
    for channel in range(channels):
        prev = 0
        for byte in data[channel::channels]:
            out.append((prev - byte) & 0xFF)
            prev = byte
    return bytes(out)


# ----- RAR 2.9 / 3.x -----


def _slot(bases: Sequence[int], bits: Sequence[int], value: int) -> Tuple[int, int, int]:
    for slot in range(len(bases) - 1, -1, -1):
        if bases[slot] <= value:
            assert value - bases[slot] < (1 << bits[slot]), (value, slot)
            return slot, value - bases[slot], bits[slot]
    raise ValueError(value)


def _ops3(toks: Iterable[Token], state: Lz) -> List[Tuple[str, int, int, int]]:
    ops: List[Tuple[str, int, int, int]] = []
    for tok in toks:
        if tok[0] == "lit":
            ops.append(("main", tok[1], 0, 0))
        elif tok[0] == "filter":
            code = tok[1]
            ops.append(("main", 257, 0, 0))
            flags = tok[2]
            ops.append(("raw", 0, flags, 8))
            if flags & 7 == 6:
                ops.append(("raw", 0, len(code) - 7, 8))
            elif flags & 7 == 7:
                ops.append(("raw", 0, len(code), 16))
            for byte in code:
                ops.append(("raw", 0, byte, 8))
        else:
            _name, length, dist = tok
            old = state.old
            if (dist, length) == state.last:
                ops.append(("main", 258, 0, 0))
                continue
            if dist in old:
                index = old.index(dist)
                old.insert(0, old.pop(index))
                ops.append(("main", 259 + index, 0, 0))
                ops.append(("len", *_slot(rar3.LENGTH_BASES, rar3.LENGTH_BITS, length - 2)))
            elif length == 2 and dist <= 256:
                slot, value, bits = _slot(rar3.SHORT_BASES, rar3.SHORT_BITS, dist - 1)
                ops.append(("main", 263 + slot, value, bits))
                old.insert(0, dist)
                old.pop()
            else:
                coded = length - (dist >= 0x2000) - (dist >= 0x40000)
                slot, value, bits = _slot(rar3.LENGTH_BASES, rar3.LENGTH_BITS, coded - 3)
                ops.append(("main", 271 + slot, value, bits))
                slot, value, bits = _slot(rar3.OFFSET_BASES, rar3.OFFSET_BITS, dist - 1)
                if slot > 9 and bits:
                    ops.append(("off", slot, value >> 4, bits - 4))
                    ops.append(("low", value & 15, 0, 0))
                else:
                    ops.append(("off", slot, value, bits))
                old.insert(0, dist)
                old.pop()
            state.last = (dist, length)
    return ops


_SIZES3 = {"main": rar3.MAIN, "off": rar3.OFFSET, "low": rar3.LOW, "len": rar3.LENGTH}


def _lz_block3(bw: BitWriter, ops: Sequence[Tuple[str, int, int, int]], end: Optional[int], previous: Optional[List[int]]) -> List[int]:
    """One LZ table and its symbols. ``end``: ``None`` (a table follows), or the new-table flag of the file end."""
    bw.align()
    bw.put(0, 1)  # an LZ block
    lengths: List[int] = []
    tables = {}
    for name in ("main", "off", "low", "len"):
        freqs = [0] * _SIZES3[name]
        for table, symbol, _value, _bits in ops:
            if table == name:
                freqs[symbol] += 1
        if name == "main":
            freqs[256] += 1
        part = code_lengths(freqs)
        lengths += part
        tables[name] = codes(part)
    if previous is None:
        bw.put(0, 1)
        _write_tables(bw, lengths)
    else:  # keep the old lengths: the new ones are written as differences, modulo 16
        bw.put(1, 1)
        # (repeats and zero runs set lengths outright, so only plain values are used here)
        _write_tables(bw, [(new - old) & 15 for new, old in zip(lengths, previous)], runs=False)
    for table, symbol, value, bits in ops:
        if table != "raw":
            bw.put(*tables[table][symbol])
        bw.put(value, bits)
    bw.put(*tables["main"][256])
    if end is None:
        bw.put(1, 1)  # a new table follows at once
    else:
        bw.put(0, 1)
        bw.put(end, 1)
    return lengths


def pack3(toks: Sequence[Token], state: Optional[Lz] = None, tables: int = 1, keep_lengths: bool = False) -> bytes:
    """The RAR 2.9/3.x packed data of one file, as LZ blocks.

    Args:
        toks: The file as tokens.
        state: Solid state.
        tables: Number of tables to spread the tokens over (a new table inside the file).
        keep_lengths: Write the later tables as differences to the one before.
    """
    state = state or Lz()
    toks = list(toks)
    step = max(1, -(-len(toks) // tables))
    chunks = [toks[i : i + step] for i in range(0, len(toks), step)] or [[]]
    bw = BitWriter()
    previous: Optional[List[int]] = None
    for number, chunk in enumerate(chunks):
        last = number == len(chunks) - 1
        lengths = _lz_block3(bw, _ops3(chunk, state), 1 if last else None, previous if keep_lengths else None)
        previous = lengths
    return bw.bytes()


class RangeEncoder:
    """The carry-less range coder that ``ppmd7.RangeDecoder`` reads."""


    def __init__(self) -> None:
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray()


    def encode(self, start: int, size: int, total: int) -> None:
        self.range //= total
        self.low = (self.low + start * self.range) & 0xFFFFFFFF
        self.range = (self.range * size) & 0xFFFFFFFF
        while True:
            if (self.low ^ ((self.low + self.range) & 0xFFFFFFFF)) >= 1 << 24:
                if self.range >= 0x8000:
                    break
                self.range = (-self.low) & 0x7FFF
            self.out.append(self.low >> 24)
            self.low = (self.low << 8) & 0xFFFFFFFF
            self.range = (self.range << 8) & 0xFFFFFFFF


    def finish(self) -> bytes:
        return bytes(self.out) + self.low.to_bytes(4, "big")


class PpmdEncoder(ppmd7.Ppmd7):
    """The model of ``ppmd7.Ppmd7`` driven with known symbols (the mirror image of ``decode_symbol``)."""


    def encode_symbol(self, rc: RangeEncoder, symbol: int) -> None:
        mem = self.mem
        g16, g32, p16 = ppmd7._g16, ppmd7._g32, ppmd7._p16
        ctx = self.min_context
        num_stats = g16(mem, ctx)[0]
        mask = bytearray(b"\xff" * 256)
        if num_stats != 1:
            s = g32(mem, ctx + 4)[0]
            summ = g16(mem, ctx + 2)[0]
            hi = mem[s + 1]
            if mem[s] == symbol:
                rc.encode(0, hi, summ)
                self.found_state = s
                self.prev_success = 1 if 2 * hi > summ else 0
                self.run_length += self.prev_success
                p16(mem, ctx + 2, (summ + 4) & 0xFFFF)
                mem[s + 1] = hi + 4
                if hi + 4 > ppmd7.MAX_FREQ:
                    self._rescale()
                self._next_context()
                return
            self.prev_success = 0
            for _ in range(num_stats - 1):
                s += 6
                freq = mem[s + 1]
                if mem[s] == symbol:
                    rc.encode(hi, freq, summ)
                    freq += 4
                    mem[s + 1] = freq
                    p16(mem, ctx + 2, (summ + 4) & 0xFFFF)
                    if freq > mem[s - 5]:
                        mem[s - 6 : s], mem[s : s + 6] = mem[s : s + 6], mem[s - 6 : s]
                        s -= 6
                        self.found_state = s
                        if freq > ppmd7.MAX_FREQ:
                            self._rescale()
                    else:
                        self.found_state = s
                    self._next_context()
                    return
                hi += freq
            self.hi_bits_flag = ppmd7.HB2FLAG[mem[self.found_state]]
            rc.encode(hi, summ - hi, summ)
            stats = g32(mem, ctx + 4)[0]
            for at in range(stats, stats + num_stats * 6, 6):
                mask[mem[at]] = 0
        else:
            one = ctx + 2
            suffix = g32(mem, ctx + 8)[0]
            self.hi_bits_flag = ppmd7.HB2FLAG[mem[self.found_state]]
            index = (
                (mem[one + 1] - 1) * 64 + self.prev_success + ppmd7.NS2BS[g16(mem, suffix)[0] - 1] + self.hi_bits_flag
                + 2 * ppmd7.HB2FLAG[mem[one]] + ((self.run_length >> 26) & 0x20)
            )  # fmt: skip
            prob = self.bin_summ[index]
            mean = (prob + 32) >> 7
            if mem[one] == symbol:
                rc.encode(0, prob, ppmd7.BIN_SCALE)
                self.bin_summ[index] = (prob + 128 - mean) & 0xFFFF
                self.found_state = one
                if mem[one + 1] < 128:
                    mem[one + 1] += 1
                self.prev_success = 1
                self.run_length += 1
                self._next_context()
                return
            rc.encode(prob, ppmd7.BIN_SCALE - prob, ppmd7.BIN_SCALE)
            prob = (prob - mean) & 0xFFFF
            self.bin_summ[index] = prob
            self.init_esc = ppmd7.EXP_ESCAPE[prob >> 10]
            mask[mem[one]] = 0
            self.prev_success = 0
        while True:
            num_masked = g16(mem, ctx)[0]
            while True:
                self.order_fall += 1
                ctx = g32(mem, ctx + 8)[0]
                assert ctx, "symbol cannot be coded"
                num_stats = g16(mem, ctx)[0]
                if num_stats != num_masked:
                    break
            self.min_context = ctx
            s = g32(mem, ctx + 4)[0]
            ps: List[int] = []
            num = num_stats - num_masked
            while len(ps) != num:
                if mask[mem[s]]:
                    ps.append(s)
                s += 6
            total = sum(mem[s + 1] for s in ps)
            if num_stats != 256:
                summ = g16(mem, ctx + 2)[0]
                see = self.see[ppmd7.NS2INDX[num - 1]][
                    (num < g16(mem, g32(mem, ctx + 8)[0])[0] - num_stats) + 2 * (summ < 11 * num_stats)
                    + 4 * (num_masked > num) + self.hi_bits_flag
                ]  # fmt: skip
                r = see[0] >> see[1]
                see[0] = (see[0] - r) & 0xFFFF
                esc = r + (r == 0)
            else:
                see = self.dummy_see
                esc = 1
            low = 0
            for s in ps:
                freq = mem[s + 1]
                if mem[s] == symbol:
                    rc.encode(low, freq, total + esc)
                    if see[1] < ppmd7.PERIOD_BITS:
                        see[2] = (see[2] - 1) & 0xFF
                        if see[2] == 0:
                            see[0] = (see[0] << 1) & 0xFFFF
                            see[2] = (3 << see[1]) & 0xFF
                            see[1] += 1
                    self.found_state = s
                    p16(mem, ctx + 2, (g16(mem, ctx + 2)[0] + 4) & 0xFFFF)
                    mem[s + 1] = freq + 4
                    if freq + 4 > ppmd7.MAX_FREQ:
                        self._rescale()
                    self.run_length = self.init_rl
                    self._update_model()
                    return
                low += freq
            rc.encode(total, esc, total + esc)
            see[0] = (see[0] + total + esc) & 0xFFFF
            for s in ps:
                mask[mem[s]] = 0


def pack3_ppmd(
    items: Sequence[Token],
    order: int = 6,
    memory_mb: int = 1,
    escape: Optional[int] = None,
    end: str = "data",
    model: Optional[PpmdEncoder] = None,
) -> Tuple[bytes, PpmdEncoder]:
    """One RAR3 PPMd block: ``("lit", byte)``, ``("match", length, distance)`` (length 32..287) and ``("run", length)`` (4..259).

    Args:
        order, memory_mb: The model, started anew unless ``model`` is given (a continued model).
        escape: The escape byte (default 2, not written).
        end: ``"data"`` ends the file's data; ``"table"`` says a new table follows.

    Returns:
        The block's bytes (byte aligned) and the model, for a block that continues it.
    """
    bw = BitWriter()
    bw.put(1, 1)
    flags = (0x40 if escape is not None else 0)
    if model is None:
        model = PpmdEncoder()
        flags |= 0x20 | (order - 1)
        bw.put(flags, 7)
        bw.put(memory_mb - 1, 8)
        if escape is not None:
            bw.put(escape, 8)
            model.init_esc = escape
        model.restart(memory_mb << 20, order)
    else:
        bw.put(flags, 7)
        if escape is not None:
            bw.put(escape, 8)
            model.init_esc = escape
    esc = 2 if escape is None else escape
    rc = RangeEncoder()
    put = model.encode_symbol
    for item in items:
        if item[0] == "lit":
            put(rc, item[1])
            if item[1] == esc:
                put(rc, 1)  # any code without a meaning: the escape byte itself
        elif item[0] == "match":
            _name, length, dist = item
            put(rc, esc)
            put(rc, 4)
            for shift in (16, 8, 0):
                put(rc, ((dist - 2) >> shift) & 0xFF)
            put(rc, length - 32)
        else:
            put(rc, esc)
            put(rc, 5)
            put(rc, item[1] - 4)
    put(rc, esc)
    put(rc, 2 if end == "data" else 0)
    return bw.bytes() + rc.finish(), model
