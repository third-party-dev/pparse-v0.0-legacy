"""TensorFlow OrderedCode slice keys, using the documented ascending encodings."""

from __future__ import annotations


def _signed(raw: bytes, at: int) -> tuple[int, int]:
    prefix = int.from_bytes(raw[at:at + 2].ljust(2, b"\x00"), "big")
    nonnegative = bool(prefix & 0x8000)
    normalized = prefix if nonnegative else prefix ^ 0xFFFF
    length = 16 - (normalized ^ 0xFFFF).bit_length()
    if not 1 <= length <= 10 or at + length > len(raw):
        raise ValueError("invalid OrderedCode signed width")
    bits = 7 * length - 1
    value = int.from_bytes(raw[at:at + length], "big") & ((1 << bits) - 1)
    if not nonnegative:
        value -= 1 << bits
    if not -(1 << 63) <= value < 1 << 63:
        raise ValueError("OrderedCode signed value overflow")
    return value, at + length


def decode(raw: bytes) -> tuple[bytes, list[tuple[int, int | None]]]:
    """Return tensor-name bytes and (start, length) for each slice dimension."""
    if not raw.startswith(b"\0"):
        raise ValueError("missing ordered slice marker")
    name = bytearray()
    at = 1
    while at < len(raw):
        char = raw[at]
        at += 1
        if char in (0, 255):
            esc = raw[at:at + 1]
            at += 1
            if char == 0 and esc == b"\x01":
                break
            if (char, esc) not in ((0, b"\xff"), (255, b"\0")):
                raise ValueError("invalid ordered slice name escape")
        name.append(char)
    else:
        raise ValueError("missing ordered slice name terminator")
    if at >= len(raw) or raw[at] > 8:
        raise ValueError("invalid ordered rank size")
    width = raw[at]
    at += 1
    if at + width > len(raw):
        raise ValueError("truncated ordered rank")
    rank = int.from_bytes(raw[at:at + width], "big")
    at += width
    if rank > 255 or 2 * rank > len(raw) - at:
        raise ValueError("invalid ordered slice rank")
    extents = []
    for _ in range(rank):
        start, at = _signed(raw, at)
        length, at = _signed(raw, at)
        extents.append((0, None) if length == -1 else (start, length))
    if at != len(raw):
        raise ValueError("trailing ordered slice bytes")
    return bytes(name), extents
