"""Bounded raw Snappy blocks, as stored in LevelDB table blocks."""

from __future__ import annotations

from thirdparty.pparse.lib import memory
from thirdparty.pparse.lib.codecs import Codec
from thirdparty.pparse.lib.exceptions import EndOfDataException, UnsupportedFormatException

MAX_DECODED = 64 << 20


def preamble(raw: bytes) -> tuple[int, int]:
    """Return the u32 decoded length and its encoded width."""
    value = 0
    for i, byte in enumerate(raw[:5]):
        if i == 4 and byte > 15:
            raise UnsupportedFormatException("invalid Snappy decoded length")
        value |= (byte & 127) << (7 * i)
        if byte < 128:
            return value, i + 1
    raise EndOfDataException("truncated Snappy preamble")


class SnappyRawCodec(Codec):
    name = "snappy-raw"

    def decompress(self, raw: bytes) -> bytes:
        expected, pos = preamble(raw)
        if expected > MAX_DECODED:
            raise UnsupportedFormatException("Snappy block exceeds decoded byte limit")
        memory.admit(expected * 2, "raw Snappy block")
        output = bytearray()
        while pos < len(raw) and len(output) < expected:
            tag = raw[pos]
            pos += 1
            kind, code = tag & 3, tag >> 2
            if kind == 0:
                width = max(0, code - 59)
                if pos + width > len(raw):
                    raise EndOfDataException("truncated Snappy literal length")
                length = (int.from_bytes(raw[pos:pos + width], "little") if width else code) + 1
                pos += width
                if length > expected - len(output):
                    raise UnsupportedFormatException("Snappy literal exceeds decoded size")
                if pos + length > len(raw):
                    raise EndOfDataException("truncated Snappy literal")
                output.extend(memoryview(raw)[pos:pos + length])
                pos += length
                continue
            width = (1, 2, 4)[kind - 1]
            if pos + width > len(raw):
                raise EndOfDataException("truncated Snappy copy")
            offset = int.from_bytes(raw[pos:pos + width], "little")
            pos += width
            if kind == 1:
                offset |= (code & 0x38) << 5
            length = (4 + (code & 7)) if kind == 1 else code + 1
            if not 0 < offset <= len(output) or length > expected - len(output):
                raise UnsupportedFormatException("invalid Snappy copy range")
            copied = output[-offset:][:length] if offset <= length else output[-offset:-offset + length]
            output.extend((copied * ((length + len(copied) - 1) // len(copied)))[:length])
        if len(output) != expected:
            raise EndOfDataException("Snappy decoded block ends early")
        if pos != len(raw):
            raise UnsupportedFormatException("trailing bytes in Snappy block")
        return bytes(output)
