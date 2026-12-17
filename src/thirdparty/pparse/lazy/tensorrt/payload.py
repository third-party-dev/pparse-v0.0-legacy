"""Verified modern NGNE record layouts. See FORMAT-tensorrt.md."""

import struct
from math import prod

COUNT_TAG = bytes.fromhex("08 80 01 00")
TENSOR_TAG = bytes.fromhex("9f 80 01 00 26 80 01 00")
NAME_TAG = bytes.fromhex("18 80 01 00")
NAME_DATA_TAG = bytes.fromhex("01 80 0c 80 01 00")
END_TAG = bytes.fromhex("60 7f")
ARRAY_TAG = bytes.fromhex("09 80 01 00")
RANK_TAG = bytes.fromhex("07 80 01 00")
NAME_END_TAGS = ("37 80 01 00 03 80 01 00", "0e 80 01 00 07 80 01 00", "03 80 01 00")
SHAPE_LAYOUTS = {
    0xEF: (bytes.fromhex("11 80 01 00"), RANK_TAG, 4, "i", bytes.fromhex("ee 7f")),
    0xF0: (bytes.fromhex("ea 80 01 00"), ARRAY_TAG, 8, "q", bytes.fromhex("15 7f")),
}
# Observed wire IDs agree with nvinfer1::DataType in the 10.13 SDK.
DTYPES = {0: "F32", 1: "F16", 2: "I8", 3: "I32", 4: "BOOL", 8: "I64"}
MIN_TENSOR_SIZE = 188  # 46 bytes before the name, 142 through a rank-zero shape.
FATBIN_HEADER = bytes.fromhex("50 ed 55 ba 01 00 10 00")
FATBIN_ENTRY = struct.Struct("<HHIQ")
# Section-relative offsets checked against five modern NGNE samples.
WEIGHT_ARENA_TAG_OFFSET = 218
WEIGHT_TABLE_TAG = bytes.fromhex("e9 80 01 00")
WEIGHT_TABLE_FOOTER = 32
WEIGHT_SLOT = struct.Struct("<QQ")


def tensor_record(data, revision, has_next):
    if not data.startswith(TENSOR_TAG) or len(data) < MIN_TENSOR_SIZE:
        return None
    if data[8:12] != RANK_TAG or data[20:24] != NAME_TAG or data[32:38] != NAME_DATA_TAG:
        return None
    name_size, = struct.unpack_from("<Q", data, 24)
    if name_size != struct.unpack_from("<Q", data, 38)[0] or name_size > len(data) - MIN_TENSOR_SIZE:
        return None
    name_end = 46 + name_size
    try:
        name = data[46:name_end].decode("utf-8")
    except UnicodeDecodeError:
        return None
    fields = data[name_end:]
    tag, element_tag, width, code, shape_end = SHAPE_LAYOUTS[revision]
    if (
        fields[:8] != bytes.fromhex(NAME_END_TAGS[0])
        or fields[9:17] != bytes.fromhex(NAME_END_TAGS[1])
        or fields[21:25] != bytes.fromhex(NAME_END_TAGS[2])
        or fields[26:32] != b"\x01\x80" + ARRAY_TAG
        or struct.unpack_from("<Q", fields, 32)[0] != 8
        or fields[114:122] != tag + RANK_TAG
        or fields[126:132] != b"\x01\x80" + element_tag
    ):
        return None
    array = list(struct.unpack_from("<8q", fields, 40))
    dtype_id, = struct.unpack_from("<I", fields, 17)
    rank, = struct.unpack_from("<I", fields, 122)
    repeated_rank, = struct.unpack_from("<Q", fields, 132)
    end = 140 + rank * width
    if rank != repeated_rank or rank > 8 or fields[end:end + 2] != shape_end:
        return None
    next_record = fields.find(END_TAG + TENSOR_TAG, end + 2)
    table_end = fields.find(END_TAG + ARRAY_TAG, end + 2)
    boundary, other = (next_record, table_end) if has_next else (table_end, next_record)
    if boundary < 0 or 0 <= other < boundary:
        return None
    dimensions = list(struct.unpack_from("<" + code * rank, fields, 140))
    shape = [dim if dim >= 0 else None for dim in dimensions]
    return (
        {
            "name": name,
            "type": DTYPES.get(dtype_id),
            "dtype_id": dtype_id,
            "shape": shape,
            "dimensions_raw": dimensions,
            "elem_count": prod(dimensions) if all(dim >= 0 for dim in dimensions) else None,
            "storage_array_raw": array,
            "nbytes": None,
        },
        name_end + end + 2,
        name_end + boundary + len(END_TAG),
    )


def fatbin_length(read, offset, limit):
    """Confirm both length declarations and complete inner entry tiling."""
    if offset + 16 > limit:
        return None
    header = read(offset - 4, 20)
    size, = struct.unpack_from("<Q", header, 12)
    length = 16 + size
    if header[4:12] != FATBIN_HEADER or int.from_bytes(header[:4], "big") != length:
        return None
    end = offset + length
    if size < FATBIN_ENTRY.size or end > limit:
        return None
    pos = offset + 16
    while pos <= end - FATBIN_ENTRY.size:
        kind, version, header_size, padded_size = FATBIN_ENTRY.unpack(read(pos, FATBIN_ENTRY.size))
        if kind not in (1, 2) or version != 0x101 or header_size < FATBIN_ENTRY.size or not padded_size:
            return None
        pos += header_size + padded_size
        if pos == end:
            return length
    return None
