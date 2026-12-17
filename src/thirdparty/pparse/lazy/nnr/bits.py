"""MSB-first bit fields and exp-Golomb codes of the NNR high-level syntax."""

from __future__ import annotations

from . import meta


class OutOfBits(Exception):
    """The header runs past the bytes given."""


class Invalid(Exception):
    """A value breaks the syntax or a limit."""


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0  # in bits

    def left(self) -> int:
        return len(self.data) * 8 - self.pos

    def u(self, n: int) -> int:
        if n > self.left():
            raise OutOfBits()
        first, last = self.pos >> 3, (self.pos + n + 7) >> 3
        value = int.from_bytes(self.data[first:last], "big") >> (last * 8 - self.pos - n)
        self.pos += n
        return value & ((1 << n) - 1)

    def i(self, n: int) -> int:
        value = self.u(n)
        return value - (1 << n) if value >> (n - 1) else value

    def ue(self, k: int) -> int:
        value, zeros = 0, 0
        while not self.u(1):
            value += 1 << k
            k += 1
            zeros += 1
            if zeros > meta.MAX_EXP_GOLOMB_PREFIX:
                raise Invalid("exp-Golomb code is too long")
        return value + (self.u(k) if k else 0)

    def ie(self, k: int) -> int:
        value = self.ue(k)
        return (value + 1) >> 1 if value & 1 else -(value >> 1)

    def align(self) -> None:
        """byte_alignment(): a 1 bit, then zeros to the byte boundary."""
        if self.u(1) != 1 or self.u(-self.pos % 8):
            raise Invalid("bad byte alignment")

    def string(self) -> str:
        if self.pos % 8:
            raise Invalid("string is not byte aligned")
        start = self.pos >> 3
        end = self.data.find(0, start)
        if end < 0:
            raise OutOfBits()
        self.pos = (end + 1) * 8
        return self.data[start:end].decode("utf-8", "replace")

    def count(self, value: int, limit: int, min_bits: int, what: str) -> int:
        """A count read from the file, checked before anything is built from it."""
        if value > limit:
            raise Invalid(f"{what} count {value} exceeds {limit}")
        if value * min_bits > self.left():
            raise OutOfBits()
        return value
