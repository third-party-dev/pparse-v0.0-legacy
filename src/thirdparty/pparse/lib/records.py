"""Read one variable-length record ahead of a node's position, without consuming anything until it is whole."""

from __future__ import annotations

import struct
from typing import Any, List, Tuple

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

_CHUNK = 4096


class RecordReader:
    """A little-endian field cursor. Short data raises ``EndOfDataException``; ``commit`` moves the node past the record."""

    def __init__(self, ctx: Any, what: str) -> None:
        self.ctx = ctx
        self.what = what
        self.window = SourceWindow(ctx.parser().source())
        self.start = self.at = ctx.tell()
        self._data = b""
        self._base = self.at

    @property
    def offset(self) -> int:
        """The cursor's offset from the start of the extraction."""
        return self.at - self.window.start

    def take(self, length: int) -> bytes:
        begin = self.at - self._base
        if begin < 0 or begin + length > len(self._data):
            self._data = self.window.read(self.at, max(length, _CHUNK))
            self._base, begin = self.at, 0
            if len(self._data) < length:
                raise self.ctx.not_enough(self.at - self.start + length, self.at - self.start + len(self._data), self.what)
        self.at += length
        return self._data[begin : begin + length]

    def unpack(self, fmt: str) -> Tuple[Any, ...]:
        fmt = "<" + fmt
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def number(self, fmt: str) -> Any:
        return self.unpack(fmt)[0]

    def count(self, limit: int, smallest: int) -> int:
        """A u64 count of things that take at least ``smallest`` bytes each."""
        value = self.number("Q")
        if value > limit:
            raise UnsupportedFormatException(f"{self.what}: count {value} at offset {self.offset - 8} is too large")
        left = self.window.remaining(self.at)
        if left is not None and value * smallest > left:
            raise self.ctx.not_enough(self.at - self.start + value * smallest, self.at - self.start + left, self.what)
        return value

    def text(self, limit: int = 1 << 16) -> str:
        """A u64 length and that many bytes."""
        return self.take(self.count(limit, 1)).decode("utf-8", errors="replace")

    def texts(self, limit: int = 1 << 20) -> List[str]:
        return [self.text() for _ in range(self.count(limit, 8))]

    def skip(self, length: int) -> int:
        """Step over bytes that have to exist but are not read; their offset."""
        offset = self.offset
        if length:
            last = self.at + length - 1
            if not self.window.read(last, 1):
                left = self.window.remaining(self.at) or 0
                raise self.ctx.not_enough(self.at - self.start + length, self.at - self.start + left, self.what)
        self.at += length
        return offset

    def commit(self) -> None:
        self.ctx.skip(self.at - self.start)
