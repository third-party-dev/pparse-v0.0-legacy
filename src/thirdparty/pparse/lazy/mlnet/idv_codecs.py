"""Decode IDV block payloads by codec (ML.NET e33e0ef ``Codecs.cs``, ``CodecFactory.cs``; FORMAT-mlnet.md).

Every function takes the codec descriptor the IDV reader builds (``codec``, ``item``, ``shape``), the block's
uncompressed bytes and the number of items, and returns ``(values, bytes used)``. Values are plain: numbers, strings,
``None`` for a missing text or ``DvBool`` NA, lists for vectors, and ``{"length", "indices", "values"}`` for sparse ones.
"""

import struct
import zlib

import thirdparty.pparse.lib as pparse

# UnsafeTypeCodec<T> (packed little-endian values) and the old Dv* names registered for the same layouts.
FIXED = {
    "SByte": "b", "Byte": "B", "Int16": "h", "UInt16": "H", "Int32": "i", "UInt32": "I", "Int64": "q",
    "UInt64": "Q", "Single": "f", "Double": "d", "TimeSpan": "q", "DvTimeSpan": "q", "DateTime": "q",
    "DvDateTime": "q",
}  # fmt: skip
TEXT_MISSING = 1 << 31  # TextCodec: high bit of an end boundary marks a missing value
MAX_ITEMS = 50_000_000


def _need(raw, at, size, what):
    if at + size > len(raw):
        raise pparse.UnsupportedFormatException(f"IDV {what} runs past its block ({at + size} > {len(raw)})")


def decode(desc, raw, items, depth=0):
    """``items`` values of ``desc`` from ``raw``; ``(values, used)``."""
    if not 0 <= items <= MAX_ITEMS or depth > 4:
        raise pparse.UnsupportedFormatException("IDV item count outside reader bounds")
    name = desc["codec"]
    if name in FIXED:
        fmt = FIXED[name]
        size = struct.calcsize("<" + fmt) * items
        _need(raw, 0, size, name)
        return list(struct.unpack_from(f"<{items}{fmt}", raw)), size
    if name == "Key2":  # KeyCodec: identical to the inner codec's packed values
        return decode(desc["item"], raw, items, depth + 1)
    if name == "DataViewRowId":  # two u64 per value: low, high
        _need(raw, 0, 16 * items, name)
        return [list(struct.unpack_from("<QQ", raw, 16 * k)) for k in range(items)], 16 * items
    if name == "Boolean":  # BoolCodec: one bit per value, least significant first
        size = (items + 7) // 8
        _need(raw, 0, size, name)
        return [bool(raw[k >> 3] >> (k & 7) & 1) for k in range(items)], size
    if name == "DvBool":  # OldBoolCodec: 2 bits per value in u32 words, 0 false, 1 true, 2 NA
        words = (items + 15) // 16
        _need(raw, 0, 4 * words, name)
        packed = struct.unpack_from(f"<{words}I", raw)
        values = []
        for k in range(items):
            bits = packed[k >> 4] >> (2 * (k & 15)) & 3
            if bits == 3:
                raise pparse.UnsupportedFormatException("invalid DvBool bit pattern")
            values.append(None if bits == 2 else bool(bits))
        return values, 4 * words
    if name in ("DateTimeOffset", "DvDateTimeZone"):  # i16 offsets (minutes), then i64 ticks
        _need(raw, 0, 10 * items, name)
        offsets = struct.unpack_from(f"<{items}h", raw)
        ticks = struct.unpack_from(f"<{items}q", raw, 2 * items)
        return [{"ticks": t, "offset_minutes": o} for t, o in zip(ticks, offsets)], 10 * items
    if name == "TextSpan":
        return _text(raw, items)
    if name == "VBuffer":
        return _vbuffer(desc, raw, items, depth)
    raise pparse.UnsupportedFormatException(f"IDV codec {name!r} is not decoded")


def _leb(raw, at):
    value = shift = 0
    while True:
        _need(raw, at, 1, "LEB128")
        byte = raw[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7
        if shift > 28:
            raise pparse.UnsupportedFormatException("IDV LEB128 length too long")


def _text(raw, items):
    """TextCodec: i32 count, i32 end boundaries in UTF-16 units (high bit: missing), then one BinaryWriter string."""
    _need(raw, 0, 4 + 4 * items, "TextSpan")
    (count,) = struct.unpack_from("<i", raw)
    if count != items:
        raise pparse.UnsupportedFormatException(f"IDV text block holds {count} values, expected {items}")
    bounds = struct.unpack_from(f"<{items}I", raw, 4)
    size, at = _leb(raw, 4 + 4 * items)
    _need(raw, at, size, "TextSpan string")
    units = raw[at : at + size].decode("utf-8", errors="replace").encode("utf-16-le")
    values, start = [], 0
    for bound in bounds:
        end = bound & ~TEXT_MISSING
        if end < start or 2 * end > len(units):  # TextCodec.Reader: boundaries never decrease
            raise pparse.UnsupportedFormatException("IDV text boundaries are not increasing within the string")
        values.append(None if bound & TEXT_MISSING else units[2 * start : 2 * end].decode("utf-16-le", errors="replace"))
        start = end
    if 2 * start != len(units):
        raise pparse.UnsupportedFormatException("IDV text boundaries do not end at the string's end")
    return values, at + size


def _vbuffer(desc, raw, items, depth):
    """VBufferCodec: count, fixed length or 0 (+ lengths), counts (-1 dense), index count, indices, inner values."""
    _need(raw, 0, 8, "VBuffer")
    count, fixed = struct.unpack_from("<ii", raw)
    if count != items or fixed < 0:
        raise pparse.UnsupportedFormatException(f"IDV vector block holds {count} vectors, expected {items}")
    at = 8
    if fixed:
        lengths = [fixed] * items
    else:
        _need(raw, at, 4 * items, "VBuffer lengths")
        lengths = list(struct.unpack_from(f"<{items}i", raw, at))
        at += 4 * items
    _need(raw, at, 4 * items + 4, "VBuffer counts")
    counts = struct.unpack_from(f"<{items}i", raw, at)
    at += 4 * items
    (total,) = struct.unpack_from("<i", raw, at)
    at += 4
    if total != sum(c for c in counts if c >= 0) or any(n < 0 for n in lengths) or any(c > n for c, n in zip(counts, lengths)):
        raise pparse.UnsupportedFormatException("IDV vector counts do not add up")
    _need(raw, at, 4 * total, "VBuffer indices")
    indices = struct.unpack_from(f"<{total}i", raw, at)
    at += 4 * total
    inner = sum(n if c < 0 else c for c, n in zip(counts, lengths))
    values, used = decode(desc["item"], raw[at:], inner, depth + 1)
    out, v, i = [], 0, 0
    for length, active in zip(lengths, counts):
        if active < 0:
            out.append(values[v : v + length])
            v += length
        else:
            picked = list(indices[i : i + active])
            if any(not 0 <= k < length for k in picked) or picked != sorted(set(picked)):
                raise pparse.UnsupportedFormatException("IDV sparse indices are outside the vector or unordered")
            out.append({"length": length, "indices": picked, "values": values[v : v + active]})
            v += active
            i += active
    return out, at + used


def inflate(raw, compression, expected, limit):
    """Undo a block's compression (0 none, 1 raw DEFLATE, 2 zlib). ``expected`` is the declared uncompressed length,
    checked exactly, or ``None`` (metadata blocks declare none): then anything up to ``limit`` bytes is accepted."""
    cap = limit if expected is None else expected
    if cap < 0 or cap > limit:
        raise pparse.UnsupportedFormatException(f"IDV block of {cap} bytes exceeds the {limit}-byte limit")
    if compression == 0:
        data = raw
    elif compression in (1, 2):
        pparse.memory.admit(cap, "IDV block")
        inflater = zlib.decompressobj(-15 if compression == 1 else 15)
        try:
            data = inflater.decompress(raw, cap + 1)
        except zlib.error as error:
            raise pparse.UnsupportedFormatException(f"IDV block does not inflate: {error}") from None
        if not inflater.eof:
            raise pparse.UnsupportedFormatException("IDV block is cut short or inflates past its limit")
    else:
        raise pparse.UnsupportedFormatException(f"unknown IDV compression kind {compression}")
    if len(data) > cap or expected is not None and len(data) != expected:
        raise pparse.UnsupportedFormatException(f"IDV block inflates to {len(data)} bytes, declared {expected}")
    return data
