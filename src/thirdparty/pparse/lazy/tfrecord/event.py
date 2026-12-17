"""The bounded subset of the TensorBoard Event schema used for provenance.

See TensorBoard's tensorboard/compat/proto/event.proto. Embedded messages
receive independent ranges, so graph bytes need no interpretation here.
"""

from __future__ import annotations

import io
import struct
from typing import Iterator

import thirdparty.pparse.lib as pparse

VERSIONS = {b"brain.Event:1": 1, b"brain.Event:2": 2}
MAX_FIELDS = 4096
MAX_STRING = 4096


def _fields(reader: pparse.Range) -> Iterator[tuple[int, int, int, int]]:
    """Yield field number, wire type, absolute value offset and size."""
    limit = reader.start() + reader.length()
    for _ in range(MAX_FIELDS):
        if reader.tell() == limit:
            return
        tag = _varint(reader)
        field, wire = tag >> 3, tag & 7
        if not 0 < field < 1 << 29:
            raise ValueError("invalid Event field number")
        offset = reader.tell()
        if wire == 0:
            _varint(reader)
            size = reader.tell() - offset
        elif wire in (1, 2, 5):
            size = _varint(reader) if wire == 2 else (8 if wire == 1 else 4)
            offset = reader.tell()
            if size > limit - offset:
                raise ValueError("Event field extends beyond its message")
            reader.seek(offset + size)
        else:
            raise ValueError("unsupported Event wire type")
        yield field, wire, offset, size
    raise ValueError("Event field limit exceeded")


def _varint(reader: pparse.Reader) -> int:
    value = 0
    for i, byte in enumerate(reader.peek(10)):
        if i == 9 and byte > 1:
            break
        value |= (byte & 127) << (7 * i)
        if byte < 128:
            reader.skip(i + 1)
            return value
    raise ValueError("invalid Event varint")


def metadata(reader: pparse.Range, origin: int) -> dict:
    """Read selected fields and preserve absolute bounds until conversion to stream offsets."""
    result: dict = {}
    data = reader.data()
    for field, wire, offset, size in _fields(reader.dup()):
        if (field, wire) == (1, 1):
            result["wall_time"] = struct.unpack("<d", data.open(offset).peek(8))[0]
        elif (field, wire) == (2, 0):
            value = _varint(pparse.Range(data.open(offset), size))
            result["step"] = value if value < 1 << 63 else value - (1 << 64)
        elif (field, wire) == (3, 2):
            result.pop("graph", None)
            result.pop("version", None)
            if size == 13:
                version = VERSIONS.get(bytes(data.open(offset).peek(size)))
                if version is not None:
                    result["version"] = version
        elif field in (4, 9) and wire == 2:
            result.pop("version", None)
            result["graph"] = {
                "name": "GraphDef" if field == 4 else "MetaGraphDef",
                "offset": offset - origin,
                "length": size,
            }
        elif field in (5, 6, 7, 8) and wire == 2:
            result.pop("graph", None)
            result.pop("version", None)
        elif (field, wire) == (10, 2):
            source = pparse.Range(data.open(offset), size)
            for number, kind, start, length in _fields(source):
                if (number, kind) == (1, 2) and length <= MAX_STRING:
                    result["writer"] = bytes(data.open(start).peek(length)).decode("utf-8")
    return result


def version_from_bytes(payload: bytes) -> int | None:
    data = pparse.BytesIoData(bytes_io=io.BytesIO(payload))
    try:
        return metadata(pparse.Range(data.open(), len(payload)), 0).get("version")
    except (ValueError, struct.error, pparse.EndOfDataException):
        return None
