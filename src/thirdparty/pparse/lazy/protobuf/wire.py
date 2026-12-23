"""Walk protobuf wire data without a schema, for probes: protobuf has no signature, only fields that fit."""

from __future__ import annotations

from typing import Iterator, Optional, Tuple


def varint(data: bytes, at: int) -> Optional[Tuple[int, int]]:
    value = 0
    for index in range(10):
        if at + index >= len(data):
            return None
        value |= (data[at + index] & 0x7F) << (7 * index)
        if data[at + index] < 0x80:
            return value, at + index + 1
    return None


def fields(data: bytes, size: Optional[int]) -> Iterator[Tuple[int, int, Optional[bytes]]]:
    """``(number, wire, body)`` for the fields in ``data``; the body is ``None`` when cut. ``(0, 0, None)``: not protobuf."""
    at = 0
    while at < len(data):
        key = varint(data, at)
        if key is None:
            return
        number, wire = key[0] >> 3, key[0] & 7
        at = key[1]
        if wire == 2:
            length = varint(data, at)
            if length is None:
                return
            at = length[1] + length[0]
            if size is not None and at > size:
                yield 0, 0, None
                return
            yield number, wire, data[length[1] : at] if at <= len(data) else None
        elif wire == 0:
            value = varint(data, at)
            if value is None:
                return
            at = value[1]
            yield number, wire, b""
        elif wire in (1, 5):
            at += 8 if wire == 1 else 4
            yield number, wire, b""
        else:
            yield 0, 0, None
            return
