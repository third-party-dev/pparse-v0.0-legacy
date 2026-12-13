"""PPMd variant H (PPMd7) decoding, with the range decoder RAR 3.x uses.

A port of the public-domain PPMd var.H model (Dmitry Shkarin 2001; Igor Pavlov's 2010 C
version, as carried in libarchive). The model lives in one byte arena with 32-bit offsets,
exactly as in the C code: when the arena runs out the model starts over, so the allocator has
to behave the same or the decoded bytes differ.

Arena records (little-endian):

```text
context (12 bytes): u16 NumStats, u16 SummFreq, u32 Stats, u32 Suffix
                    with NumStats == 1 the single state lies at offset 2 (over SummFreq and Stats)
state   (6 bytes):  u8 Symbol, u8 Freq, u32 Successor
free node (12):     u16 Stamp, u16 NU, u32 Next, u32 Prev   (the first u32 is also the free-list link)
```

Pure Python: expect in the order of 100 KB/s.
"""

from __future__ import annotations

import struct
from typing import Any, List

MAX_ORDER = 64
MAX_FREQ = 124
UNIT = 12
NUM_INDEXES = 38
BIN_SCALE = 1 << 14
PERIOD_BITS = 7
INIT_BIN_ESC = (0x3CDD, 0x1F3F, 0x59BF, 0x48F3, 0x64A1, 0x5ABC, 0x6632, 0x6051)
EXP_ESCAPE = (25, 14, 9, 7, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2)
_M32 = 0xFFFFFFFF
_TOP = 1 << 24

_g16 = struct.Struct("<H").unpack_from
_p16 = struct.Struct("<H").pack_into
_g32 = struct.Struct("<I").unpack_from
_p32 = struct.Struct("<I").pack_into


class PpmdError(Exception):
    """The data cannot be a PPMd stream of this model."""


def _tables() -> Any:
    units2indx = [0] * 128
    indx2units = [0] * NUM_INDEXES
    k = 0
    for i in range(NUM_INDEXES):
        step = 4 if i >= 12 else (i >> 2) + 1
        for _ in range(step):
            units2indx[k] = i
            k += 1
        indx2units[i] = k
    ns2bs = [0, 2] + [4] * 9 + [6] * (256 - 11)
    ns2indx = [0, 1, 2] + [0] * 253
    m, k = 3, 1
    for i in range(3, 256):
        ns2indx[i] = m
        k -= 1
        if k == 0:
            m += 1
            k = m - 2
    hb2flag = [0] * 0x40 + [8] * (0x100 - 0x40)
    return units2indx, indx2units, ns2bs, ns2indx, hb2flag


U2I, I2U, NS2BS, NS2INDX, HB2FLAG = _tables()


class RangeDecoder:
    """The range decoder of RAR 3.x PPMd blocks, reading bytes of ``data`` from ``pos`` on."""


    def __init__(self, data: Any, pos: int) -> None:
        self.data = data
        self.pos = pos
        self.low = 0
        self.bottom = 0x8000
        self.range = _M32
        code = 0
        for _ in range(4):
            code = (code << 8) | self._byte()
        self.code = code
        if code == _M32:
            raise PpmdError("range decoder start value")


    def _byte(self) -> int:
        at = self.pos
        self.pos = at + 1
        return self.data[at] if at < len(self.data) else 0


    def threshold(self, total: int) -> int:
        self.range //= total
        return ((self.code - self.low) & _M32) // self.range  # ZeroDivisionError: corrupt, caught by the caller


    def decode(self, start: int, size: int) -> None:
        low = (self.low + start * self.range) & _M32
        rng = (self.range * size) & _M32
        code = self.code
        bottom = self.bottom
        data = self.data
        at = self.pos
        end = len(data)
        while True:
            if (low ^ ((low + rng) & _M32)) >= _TOP:
                if rng >= bottom:
                    break
                rng = (-low) & (bottom - 1)
            code = ((code << 8) | (data[at] if at < end else 0)) & _M32
            at += 1
            rng = (rng << 8) & _M32
            low = (low << 8) & _M32
        self.low, self.range, self.code, self.pos = low, rng, code, at


    def decode_bit(self, size0: int) -> int:
        if self.threshold(BIN_SCALE) < size0:
            self.decode(0, size0)
            return 0
        self.decode(size0, BIN_SCALE - size0)
        return 1


class Ppmd7:
    """The PPMd var.H model. ``restart(memory, order)`` sets it up; ``decode_symbol(rc)`` gives bytes."""


    def __init__(self) -> None:
        self.mem = bytearray()
        self.size = 0
        self.init_esc = 0
        self.max_order = 0


    # ----- set-up -----
    def restart(self, size: int, max_order: int) -> None:
        """Start a model of ``size`` bytes of memory and the given order."""
        if size < UNIT:
            raise PpmdError("model memory too small")
        if self.size != size:
            self.align = 4 - (size & 3)
            self.mem = bytearray(self.align + size + UNIT)
            self.size = size
        self.max_order = max_order
        self._restart_model()
        self.dummy_see = [0, PERIOD_BITS, 64]


    def _restart_model(self) -> None:
        mem = self.mem
        self.free = [0] * NUM_INDEXES
        self.text = self.align
        self.hi_unit = self.text + self.size
        self.lo_unit = self.units_start = self.hi_unit - self.size // 8 // UNIT * 7 * UNIT
        self.glue_count = 0
        self.order_fall = self.max_order
        self.run_length = self.init_rl = -(self.max_order if self.max_order < 12 else 12) - 1
        self.prev_success = 0
        self.hi_unit -= UNIT
        ctx = self.min_context = self.max_context = self.hi_unit
        _p32(mem, ctx + 8, 0)
        _p16(mem, ctx, 256)
        _p16(mem, ctx + 2, 257)
        stats = self.found_state = self.lo_unit
        self.lo_unit += 128 * UNIT
        _p32(mem, ctx + 4, stats)
        for i in range(256):
            at = stats + i * 6
            mem[at] = i
            mem[at + 1] = 1
            _p32(mem, at + 2, 0)
        self.bin_summ = bin_summ = [0] * (128 * 64)
        for i in range(128):
            for k in range(8):
                value = BIN_SCALE - INIT_BIN_ESC[k] // (i + 2)
                for m in range(0, 64, 8):
                    bin_summ[i * 64 + k + m] = value
        self.see = [[[(5 * i + 10) << (PERIOD_BITS - 4), PERIOD_BITS - 4, 4] for _k in range(16)] for i in range(25)]
        self.hi_bits_flag = 0


    # ----- allocator -----
    def _insert(self, node: int, indx: int) -> None:
        _p32(self.mem, node, self.free[indx])
        self.free[indx] = node


    def _remove(self, indx: int) -> int:
        node = self.free[indx]
        self.free[indx] = _g32(self.mem, node)[0]
        return node


    def _split(self, ptr: int, old_indx: int, new_indx: int) -> None:
        nu = I2U[old_indx] - I2U[new_indx]
        ptr += I2U[new_indx] * UNIT
        i = U2I[nu - 1]
        if I2U[i] != nu:
            i -= 1
            k = I2U[i]
            self._insert(ptr + k * UNIT, nu - k - 1)
        self._insert(ptr, i)


    def _glue(self) -> None:
        mem = self.mem
        head = self.align + self.size
        n = head
        self.glue_count = 255
        free = self.free
        for i in range(NUM_INDEXES):
            nu = I2U[i]
            nxt = free[i]
            free[i] = 0
            while nxt:
                node = nxt
                _p32(mem, node + 4, n)
                _p32(mem, n + 8, nxt)
                n = nxt
                nxt = _g32(mem, node)[0]
                _p16(mem, node, 0)
                _p16(mem, node + 2, nu)
        _p16(mem, head, 1)
        _p32(mem, head + 4, n)
        _p32(mem, n + 8, head)
        if self.lo_unit != self.hi_unit:
            _p16(mem, self.lo_unit, 1)
        while n != head:
            node = n
            nu = _g16(mem, node + 2)[0]
            while True:
                node2 = n + nu * UNIT
                nu += _g16(mem, node2 + 2)[0]
                if _g16(mem, node2)[0] != 0 or nu >= 0x10000:
                    break
                prev, nxt = _g32(mem, node2 + 8)[0], _g32(mem, node2 + 4)[0]
                _p32(mem, prev + 4, nxt)
                _p32(mem, nxt + 8, prev)
                _p16(mem, node + 2, nu)
            n = _g32(mem, node + 4)[0]
        n = _g32(mem, head + 4)[0]
        while n != head:
            node = n
            nxt = _g32(mem, node + 4)[0]
            nu = _g16(mem, node + 2)[0]
            while nu > 128:
                self._insert(node, NUM_INDEXES - 1)
                nu -= 128
                node += 128 * UNIT
            i = U2I[nu - 1]
            if I2U[i] != nu:
                i -= 1
                k = I2U[i]
                self._insert(node + k * UNIT, nu - k - 1)
            self._insert(node, i)
            n = nxt


    def _alloc_rare(self, indx: int) -> int:
        if self.glue_count == 0:
            self._glue()
            if self.free[indx]:
                return self._remove(indx)
        i = indx
        while True:
            i += 1
            if i == NUM_INDEXES:
                size = I2U[indx] * UNIT
                self.glue_count -= 1
                if self.units_start - self.text > size:
                    self.units_start -= size
                    return self.units_start
                return 0
            if self.free[i]:
                break
        ptr = self._remove(i)
        self._split(ptr, i, indx)
        return ptr


    def _alloc(self, indx: int) -> int:
        if self.free[indx]:
            return self._remove(indx)
        size = I2U[indx] * UNIT
        if size <= self.hi_unit - self.lo_unit:
            ptr = self.lo_unit
            self.lo_unit += size
            return ptr
        return self._alloc_rare(indx)


    def _shrink(self, old: int, old_nu: int, new_nu: int) -> int:
        i0, i1 = U2I[old_nu - 1], U2I[new_nu - 1]
        if i0 == i1:
            return old
        if self.free[i1]:
            ptr = self._remove(i1)
            self.mem[ptr : ptr + new_nu * UNIT] = self.mem[old : old + new_nu * UNIT]
            self._insert(old, i0)
            return ptr
        self._split(old, i0, i1)
        return old


    # ----- model -----
    def _create_successors(self, skip: bool) -> int:
        mem = self.mem
        c = self.min_context
        found = self.found_state
        up_branch = _g32(mem, found + 2)[0]
        symbol = mem[found]
        ps: List[int] = [] if skip else [found]
        while True:
            suffix = _g32(mem, c + 8)[0]
            if not suffix:
                break
            c = suffix
            if _g16(mem, c)[0] != 1:
                s = _g32(mem, c + 4)[0]
                while mem[s] != symbol:
                    s += 6
            else:
                s = c + 2
            successor = _g32(mem, s + 2)[0]
            if successor != up_branch:
                c = successor
                if not ps:
                    return c
                break
            ps.append(s)
            if len(ps) > MAX_ORDER:
                raise PpmdError("context chain too long")
        up_symbol = mem[up_branch]
        if _g16(mem, c)[0] == 1:
            up_freq = mem[c + 3]
        else:
            s = _g32(mem, c + 4)[0]
            while mem[s] != up_symbol:
                s += 6
            cf = mem[s + 1] - 1
            s0 = _g16(mem, c + 2)[0] - _g16(mem, c)[0] - cf
            up_freq = (1 + ((5 * cf > s0) if 2 * cf <= s0 else (2 * cf + 3 * s0 - 1) // (2 * s0))) & 0xFF
        while ps:
            if self.hi_unit != self.lo_unit:
                self.hi_unit -= UNIT
                c1 = self.hi_unit
            elif self.free[0]:
                c1 = self._remove(0)
            else:
                c1 = self._alloc_rare(0)
                if not c1:
                    return 0
            _p16(mem, c1, 1)
            mem[c1 + 2] = up_symbol
            mem[c1 + 3] = up_freq
            _p32(mem, c1 + 4, up_branch + 1)
            _p32(mem, c1 + 8, c)
            _p32(mem, ps.pop() + 2, c1)
            c = c1
        return c


    def _update_model(self) -> None:
        mem = self.mem
        found = self.found_state
        f_symbol, f_freq = mem[found], mem[found + 1]
        f_successor = _g32(mem, found + 2)[0]
        min_context = self.min_context
        suffix = _g32(mem, min_context + 8)[0]
        if f_freq < MAX_FREQ // 4 and suffix:
            c = suffix
            if _g16(mem, c)[0] == 1:
                if mem[c + 3] < 32:
                    mem[c + 3] += 1
            else:
                s = _g32(mem, c + 4)[0]
                if mem[s] != f_symbol:
                    while True:
                        s += 6
                        if mem[s] == f_symbol:
                            break
                    if mem[s + 1] >= mem[s - 5]:
                        mem[s - 6 : s], mem[s : s + 6] = mem[s : s + 6], mem[s - 6 : s]
                        s -= 6
                if mem[s + 1] < MAX_FREQ - 9:
                    mem[s + 1] += 2
                    _p16(mem, c + 2, (_g16(mem, c + 2)[0] + 2) & 0xFFFF)
        if self.order_fall == 0:
            self.min_context = self.max_context = c = self._create_successors(True)
            if not c:
                self._restart_model()
                return
            _p32(mem, self.found_state + 2, c)
            return
        mem[self.text] = f_symbol
        self.text += 1
        successor = self.text
        if self.text >= self.units_start:
            self._restart_model()
            return
        if f_successor:
            if f_successor <= successor:
                cs = self._create_successors(False)
                if not cs:
                    self._restart_model()
                    return
                f_successor = cs
            self.order_fall -= 1
            if self.order_fall == 0:
                successor = f_successor
                self.text -= self.max_context != self.min_context
        else:
            _p32(mem, self.found_state + 2, successor)
            f_successor = self.min_context
        min_context = self.min_context
        ns = _g16(mem, min_context)[0]
        f_freq = mem[self.found_state + 1]
        s0 = _g16(mem, min_context + 2)[0] - ns - (f_freq - 1)
        c = self.max_context
        while c != min_context:
            ns1 = _g16(mem, c)[0]
            if ns1 != 1:
                if not ns1 & 1:
                    old_nu = ns1 >> 1
                    i = U2I[old_nu - 1]
                    if i != U2I[old_nu]:
                        ptr = self._alloc(i + 1)
                        if not ptr:
                            self._restart_model()
                            return
                        old = _g32(mem, c + 4)[0]
                        mem[ptr : ptr + old_nu * UNIT] = mem[old : old + old_nu * UNIT]
                        self._insert(old, i)
                        _p32(mem, c + 4, ptr)
                summ = _g16(mem, c + 2)[0]
                summ = (summ + (2 * ns1 < ns) + 2 * ((4 * ns1 <= ns) & (summ <= 8 * ns1))) & 0xFFFF
            else:
                s = self._alloc(0)
                if not s:
                    self._restart_model()
                    return
                mem[s : s + 6] = mem[c + 2 : c + 8]
                _p32(mem, c + 4, s)
                freq = mem[s + 1]
                freq = freq << 1 if freq < MAX_FREQ // 4 - 1 else MAX_FREQ - 4
                mem[s + 1] = freq
                summ = (freq + self.init_esc + (ns > 3)) & 0xFFFF
            cf = 2 * f_freq * (summ + 6)
            sf = s0 + summ
            if cf < 6 * sf:
                cf = 1 + (cf > sf) + (cf >= 4 * sf)
                summ += 3
            else:
                cf = 4 + (cf >= 9 * sf) + (cf >= 12 * sf) + (cf >= 15 * sf)
                summ += cf
            _p16(mem, c + 2, summ & 0xFFFF)
            s = _g32(mem, c + 4)[0] + ns1 * 6
            _p32(mem, s + 2, successor)
            mem[s] = f_symbol
            mem[s + 1] = cf
            _p16(mem, c, ns1 + 1)
            c = _g32(mem, c + 8)[0]
        self.max_context = self.min_context = f_successor


    def _rescale(self) -> None:
        mem = self.mem
        ctx = self.min_context
        stats = _g32(mem, ctx + 4)[0]
        s = self.found_state
        if s != stats:
            found = bytes(mem[s : s + 6])
            mem[stats + 6 : s + 6] = mem[stats:s]
            mem[stats : stats + 6] = found
            s = stats
        esc_freq = _g16(mem, ctx + 2)[0] - mem[s + 1]
        adder = 1 if self.order_fall else 0
        freq = (mem[s + 1] + 4 + adder) >> 1
        mem[s + 1] = freq
        sum_freq = freq
        num_stats = _g16(mem, ctx)[0]
        i = num_stats - 1
        while i:
            s += 6
            freq = mem[s + 1]
            esc_freq -= freq
            freq = (freq + adder) >> 1
            mem[s + 1] = freq
            sum_freq += freq
            if freq > mem[s - 5]:
                moved = bytes(mem[s : s + 6])
                s1 = s
                while True:
                    mem[s1 : s1 + 6] = mem[s1 - 6 : s1]
                    s1 -= 6
                    if s1 == stats or moved[1] <= mem[s1 - 5]:
                        break
                mem[s1 : s1 + 6] = moved
            i -= 1
        if mem[s + 1] == 0:
            while True:
                i += 1
                s -= 6
                if mem[s + 1] != 0:
                    break
            esc_freq += i
            left = num_stats - i
            _p16(mem, ctx, left)
            if left == 1:
                state = bytearray(mem[stats : stats + 6])
                freq = state[1]
                while True:
                    freq -= freq >> 1
                    esc_freq >>= 1
                    if esc_freq <= 1:
                        break
                state[1] = freq
                self._insert(stats, U2I[((num_stats + 1) >> 1) - 1])
                self.found_state = ctx + 2
                mem[ctx + 2 : ctx + 8] = state
                return
            n0, n1 = (num_stats + 1) >> 1, (left + 1) >> 1
            if n0 != n1:
                _p32(mem, ctx + 4, self._shrink(stats, n0, n1))
        _p16(mem, ctx + 2, (sum_freq + esc_freq - (esc_freq >> 1)) & 0xFFFF)
        self.found_state = _g32(mem, ctx + 4)[0]


    def _next_context(self) -> None:
        c = _g32(self.mem, self.found_state + 2)[0]
        if self.order_fall == 0 and c > self.text:
            self.min_context = self.max_context = c
        else:
            self._update_model()


    def decode_symbol(self, rc: RangeDecoder) -> int:
        """The next byte, or a negative number when the data cannot be valid."""
        mem = self.mem
        ctx = self.min_context
        num_stats = _g16(mem, ctx)[0]
        if num_stats != 1:
            s = _g32(mem, ctx + 4)[0]
            summ = _g16(mem, ctx + 2)[0]
            count = rc.threshold(summ)
            hi = mem[s + 1]
            if count < hi:
                rc.decode(0, hi)
                self.found_state = s
                symbol = mem[s]
                # update 1_0
                self.prev_success = 1 if 2 * hi > summ else 0
                self.run_length += self.prev_success
                _p16(mem, ctx + 2, (summ + 4) & 0xFFFF)
                mem[s + 1] = hi + 4
                if hi + 4 > MAX_FREQ:
                    self._rescale()
                self._next_context()
                return symbol
            self.prev_success = 0
            i = num_stats - 1
            while i:
                s += 6
                freq = mem[s + 1]
                hi += freq
                if hi > count:
                    rc.decode(hi - freq, freq)
                    symbol = mem[s]
                    # update 1
                    freq += 4
                    mem[s + 1] = freq
                    _p16(mem, ctx + 2, (summ + 4) & 0xFFFF)
                    if freq > mem[s - 5]:
                        mem[s - 6 : s], mem[s : s + 6] = mem[s : s + 6], mem[s - 6 : s]
                        s -= 6
                        self.found_state = s
                        if freq > MAX_FREQ:
                            self._rescale()
                    else:
                        self.found_state = s
                    self._next_context()
                    return symbol
                i -= 1
            if count >= summ:
                return -2
            self.hi_bits_flag = HB2FLAG[mem[self.found_state]]
            rc.decode(hi, summ - hi)
            mask = bytearray(b"\xff" * 256)
            stats = _g32(mem, ctx + 4)[0]
            for at in range(stats, stats + num_stats * 6, 6):
                mask[mem[at]] = 0
        else:
            one = ctx + 2
            suffix = _g32(mem, ctx + 8)[0]
            self.hi_bits_flag = HB2FLAG[mem[self.found_state]]
            index = (
                (mem[one + 1] - 1) * 64
                + self.prev_success
                + NS2BS[_g16(mem, suffix)[0] - 1]
                + self.hi_bits_flag
                + 2 * HB2FLAG[mem[one]]
                + ((self.run_length >> 26) & 0x20)
            )
            prob = self.bin_summ[index]
            if rc.decode_bit(prob) == 0:
                self.bin_summ[index] = (prob + (1 << 7) - ((prob + (1 << (PERIOD_BITS - 2))) >> PERIOD_BITS)) & 0xFFFF
                self.found_state = one
                symbol = mem[one]
                freq = mem[one + 1]
                if freq < 128:
                    mem[one + 1] = freq + 1
                self.prev_success = 1
                self.run_length += 1
                self._next_context()
                return symbol
            prob = (prob - ((prob + (1 << (PERIOD_BITS - 2))) >> PERIOD_BITS)) & 0xFFFF
            self.bin_summ[index] = prob
            self.init_esc = EXP_ESCAPE[prob >> 10]
            mask = bytearray(b"\xff" * 256)
            mask[mem[one]] = 0
            self.prev_success = 0
        while True:
            num_masked = _g16(mem, ctx)[0]
            while True:
                self.order_fall += 1
                suffix = _g32(mem, ctx + 8)[0]
                if not suffix:
                    self.min_context = ctx
                    return -1
                ctx = suffix
                num_stats = _g16(mem, ctx)[0]
                if num_stats != num_masked:
                    break
            self.min_context = ctx
            hi = 0
            s = _g32(mem, ctx + 4)[0]
            ps: List[int] = []
            num = num_stats - num_masked
            while len(ps) != num:
                if mask[mem[s]]:
                    hi += mem[s + 1]
                    ps.append(s)
                s += 6
            # the escape estimate (SEE)
            if num_stats != 256:
                summ = _g16(mem, ctx + 2)[0]
                see = self.see[NS2INDX[num - 1]][
                    (num < _g16(mem, _g32(mem, ctx + 8)[0])[0] - num_stats)
                    + 2 * (summ < 11 * num_stats)
                    + 4 * (num_masked > num)
                    + self.hi_bits_flag
                ]
                r = see[0] >> see[1]
                see[0] = (see[0] - r) & 0xFFFF
                freq_sum = r + (r == 0)
            else:
                see = self.dummy_see
                freq_sum = 1
            freq_sum += hi
            count = rc.threshold(freq_sum)
            if count < hi:
                hi = 0
                for s in ps:
                    hi += mem[s + 1]
                    if hi > count:
                        break
                freq = mem[s + 1]
                rc.decode(hi - freq, freq)
                if see[1] < PERIOD_BITS:
                    see[2] = (see[2] - 1) & 0xFF
                    if see[2] == 0:
                        see[0] = (see[0] << 1) & 0xFFFF
                        see[2] = (3 << see[1]) & 0xFF
                        see[1] += 1
                self.found_state = s
                symbol = mem[s]
                # update 2
                _p16(mem, ctx + 2, (_g16(mem, ctx + 2)[0] + 4) & 0xFFFF)
                mem[s + 1] = freq + 4
                if freq + 4 > MAX_FREQ:
                    self._rescale()
                self.run_length = self.init_rl
                self._update_model()
                return symbol
            if count >= freq_sum:
                return -2
            rc.decode(hi, freq_sum - hi)
            see[0] = (see[0] + freq_sum) & 0xFFFF
            for s in ps:
                mask[mem[s]] = 0
