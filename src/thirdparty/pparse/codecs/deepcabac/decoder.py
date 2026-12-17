"""DeepCABAC level decoder for MPEG NNR, profiles 0 and 1 (docs/formats/FORMAT-nnr.md).

A Python port of the decoder of NNCodec (https://github.com/fraunhoferhhi/nncodec, commit
0e3dcd2961701572d253f175754c09952a4b44c7): ``DecLib/BinDecoder.cpp``, ``DecLib/CABACDecoder.cpp``,
``CommonLib/ContextModel.cpp``, ``ContextModeler.cpp`` and ``Scan.h``. Those files carry this notice.
The profile 1 rules follow the same files of nncodec2 (https://github.com/d-becking/nncodec2, commit
6274109aa84b283c0ed0bec055516234d2fe3c49), under the same license, Copyright (c) 2019-2025:

The copyright in this software is being made available under the Clear BSD
License, included below. No patent rights, trademark rights and/or 
other Intellectual Property Rights other than the copyrights concerning 
the Software are granted under this license.

The Clear BSD License

Copyright (c) 2019-2023, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The NNCodec Authors.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted (subject to the limitations in the disclaimer below) provided that
the following conditions are met:

     * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

     * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from this
     software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

from array import array
from typing import List, Optional, Sequence, Tuple

from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

from .tables import CURVE, PARAMETER_SETS, RPS

# Dependent quantization: the next state by (state, level & 1).
TRANSITIONS = ((0, 2), (7, 5), (1, 3), (6, 4), (2, 0), (5, 7), (3, 1), (4, 6))
MAX_PREFIX = 31  # exp-Golomb prefix bits of a remainder; more cannot fit int32


def _corrupt(why: str) -> UnsupportedFormatException:
    return UnsupportedFormatException(f"corrupt DeepCABAC data ({why})")


class Decoder:
    """One arithmetic-coded payload: the tensors of a data unit, decoded in order."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 2:
            raise _corrupt("payload is shorter than two bytes")
        self.data = bytes(data)
        self.pos = 2
        self.range = 510
        self.value = 256 * self.data[0] + self.data[1]
        self.bits_needed = -8

    def _next_byte(self) -> int:
        pos = self.pos
        if pos >= len(self.data):
            raise _corrupt("payload ends before the tensor does")
        self.pos = pos + 1
        return self.data[pos]

    # ----- bins -----

    def bin(self, ctx: List[int]) -> int:
        """A context-coded bin. ``ctx`` is ``[state0, state0 + state1, shift0, shift1]`` and adapts."""
        state0, total, shift0, shift1 = ctx
        rlps = RPS[abs(total >> 7) + (self.range & 0xE0)]
        rmps = self.range - rlps
        lps = self.value >= rmps << 7
        bit = 0 if total >= 0 else 1  # the more probable symbol, as 0 for one and 1 for zero
        if lps:
            self.value -= rmps << 7
            rmps = rlps
            bit ^= 1
        one = bit ^ 1
        shift = 9 - rmps.bit_length()
        self.range = rmps << shift
        self.value <<= shift
        self.bits_needed += shift
        if self.bits_needed >= 0:
            self.value += self._next_byte() << self.bits_needed
            self.bits_needed -= 8
        sign = 1 if one else -1
        state1 = total - state0 * 16
        state0 += sign * (CURVE[16 + (sign * state0 >> 3)] >> shift0)
        state1 += sign * (CURVE[16 + (sign * state1 >> 7)] >> shift1)
        ctx[0] = state0
        ctx[1] = state1 + 16 * state0
        return one

    def bypass(self, count: int) -> int:
        """``count`` equiprobable bins, most significant first."""
        out = 0
        for _ in range(count):
            self.value += self.value
            self.bits_needed += 1
            if self.bits_needed >= 0:
                self.value += self._next_byte()
                self.bits_needed = -8
            out += out
            if self.value >= self.range << 7:
                self.value -= self.range << 7
                out += 1
        return out

    def signed_bypass(self, count: int) -> int:
        value = self.bypass(count)
        return value - (1 << count) if value >> (count - 1) else value

    def terminate(self) -> None:
        """The terminating bin and the stop bit; the payload must end here."""
        self.range -= 2
        if self.value < self.range << 7:
            raise _corrupt("no terminating bin after the last tensor")
        if ((self.data[self.pos - 1] << (8 + self.bits_needed)) & 0xFF) != 0x80:
            raise _corrupt("no stop bit after the last tensor")
        if self.pos != len(self.data):
            raise _corrupt(f"{len(self.data) - self.pos} bytes follow the last tensor")

    # ----- levels -----

    def levels(
        self, rows: int, columns: int, flags: int, dependent: int, scan_order: int, prefix_shifts: int = 32,
        profile: int = 0, parent: int = 0, book: Optional[Tuple[int, int]] = None,
        below: Optional[Sequence[int]] = None, history: Optional[bytes] = None,
    ) -> array:
        """The int32 levels of one tensor of ``rows`` x ``columns``, in raster order.

        ``flags`` is the number of greater-than flags. A non-zero ``scan_order`` visits square blocks
        of side ``4 << scan_order``, one row of blocks after the other; every block row starts over.
        With a single block row, only the edition 1 writers (32 prefix shifts) reset the range.
        ``prefix_shifts`` is how many remainder prefix contexts code a shift parameter: 32, or 31 as
        the edition 2 test model (NCTM INCTM 2.0) writes profile 0. Profile 1 always uses 31.

        Profile 1 has its own context layout, may skip rows of zeros, and with a codebook
        (``book`` is ``(size, zero offset)``) leaves out whatever the codebook already decides.
        ``parent`` says the unit names a parent node, which adds one flag.

        Profile 1 updates may choose contexts by earlier streams, both in raster order: ``below`` is
        the levels of the previous update (temporal context modelling), ``history`` is non-zero where
        any earlier update changed the value (needed only if the payload's history flag is set).
        """
        # [state0, state0 + state1, shift0, shift1] of the default parameter set.
        def context(index: int) -> List[int]:
            shift0, shift1, total, state0 = PARAMETER_SETS[index]
            return [state0, total, shift0 + 4, shift1]

        total = rows * columns
        if profile:
            sign_at, greater_at, prefix_at = 48, 53, 53 + 4 * flags
            models = [context(0) for _ in range(prefix_at + 32 + 5)]
            chooser = models[prefix_at + 32 + 2]
            prefix_shifts = 31
        else:
            sign_at, greater_at, prefix_at = 24, 27, 27 + 2 * flags
            models = [context(0) for _ in range(prefix_at + 32 + 4)]
            chooser = models[-2]
            book = None
        size, zero = book or (0, 0)
        if not profile:
            below = history = None

        skipped = None
        with_history = 0
        if profile and columns > 1 and total > columns and size != 1:
            if parent:
                with_history = self.bypass(1)
                if with_history and history is None:
                    raise UnsupportedFormatException("history dependent contexts need the earlier streams")
            if self.bypass(1):
                skip_model = models[prefix_at + 32 + 4]
                skipped = [self.bin(skip_model) for _ in range(rows)]

        def shift_parameter(index: int) -> None:
            models[index] = context(1 + self.bypass(3) if self.bin(chooser) else 0)

        # A codebook limits the magnitudes that can occur, so some contexts are never used.
        limit = max(zero, size - 1 - zero) if size else -1
        one_sided = size > 0 and zero in (0, size - 1)
        if size != 1:
            for i in range(24 if dependent else 3):
                shift_parameter(i)
        if below is not None:
            for i in range(24, 40 if dependent else 26):
                shift_parameter(i)
        if with_history:
            for i in range(40, 48 if dependent else 41):
                shift_parameter(i)
        if not one_sided and size != 1:
            for i in range(3 if below is None else 5):
                shift_parameter(sign_at + i)
        for i in range(2 * flags):
            if limit < 0 or i < 2 * limit:
                shift_parameter(greater_at + i)
        if below is not None:
            for i in range(2 * flags, 4 * flags):
                if limit < 0 or i < 2 * (limit - 1) + 2 * flags:
                    shift_parameter(greater_at + i)
        first = flags - 1
        for i in range(prefix_shifts):
            first += 1 << i
            if limit < 0 or first < limit:
                shift_parameter(prefix_at + i)

        out = array("i", bytes(4 * total))
        if scan_order and rows > 1 and columns > 1:
            side = 4 << scan_order
            initial = [m[:2] for m in models]
        else:
            side = 0
        state = 0
        previous = 0  # class of the previous level: 0 zero, 1 negative, 2 positive
        decode = self.bin
        for block_top in range(0, rows, side or max(rows, 1)):
            if side:
                # The edition 2 writers (31 prefix shifts) leave the range alone when there is one block row.
                if rows > side or prefix_shifts == 32:
                    self.range = 256
                if block_top:
                    for model, start in zip(models, initial):
                        model[:2] = start
                    previous = 0
                segments = (
                    (y, left, min(left + side, columns))
                    for left in range(0, columns, side)
                    for y in range(block_top, min(block_top + side, rows))
                )
            else:
                segments = ((y, 0, columns) for y in range(rows))
            for row, left, right in segments:
                if skipped is not None and skipped[row]:
                    if dependent:  # as if a whole row of zeros had been decoded, once per block
                        for _ in range(columns):
                            state = TRANSITIONS[state][0]
                    continue
                for position in range(row * columns + left, row * columns + right):
                    level = 0
                    under = 0 if below is None else below[position]
                    if with_history and history[position]:
                        significance = 40 + state
                    elif under:
                        significance = 24 + 2 * state + (abs(under) > 1)
                    else:
                        significance = 3 * state + previous
                    if size != 1 and decode(models[significance]):
                        if profile and one_sided:
                            negative = 1 if zero else 0
                        else:
                            sign = (3 if under < 0 else 4) if under else previous
                            negative = decode(models[sign_at + sign])
                        # Greater-than flag j is model base + 2j; with a level below, one of the second
                        # half, the next model once j passes that level's magnitude.
                        base, cut = (greater_at + 2 * flags, abs(under)) if under else (greater_at + negative, flags)
                        most = -1 if not size else zero if negative else size - zero - 1
                        level = 1
                        if most < 0 or most > 1:
                            more = decode(models[base]) if flags else 1  # flag 0 never passes the cut
                            done = 1
                            while more and done < flags and (most < 0 or most > level + 1):
                                level += 1
                                more = decode(models[base + 2 * done + (done > cut)])
                                done += 1
                            if more and flags:
                                level += 1
                                if most < 0 or most > level:
                                    level += self._remainder(models, prefix_at, most - level if most >= 0 else -1)
                        if level > 0x3FFFFFFF:
                            raise _corrupt("level does not fit int32")
                        if negative:
                            level = -level
                    previous = 0 if not level else 1 if level < 0 else 2
                    if not dependent:
                        out[position] = level
                        continue
                    if level:
                        step = state & 1
                        out[position] = 2 * level + (step if level < 0 else -step)
                    state = TRANSITIONS[state][level & 1]
        return out

    def _remainder(self, models: list, first: int, room: int = -1) -> int:
        """The exp-Golomb remainder of a level. ``room`` (a codebook's largest remainder) cuts the prefix short."""
        value = 0
        bits = 0
        while self.bin(models[first + bits]):
            value += 1 << bits
            bits += 1
            if bits > MAX_PREFIX:
                raise _corrupt("remainder prefix is too long")
            if 0 <= room < value + (1 << bits):
                break
        return value + self.bypass(bits) if bits else value
