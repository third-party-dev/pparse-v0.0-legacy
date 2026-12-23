"""Framing constants and bounded discovery from FORMAT-cuda-fatbin.md."""

import struct

MAGIC = b"\x50\xed\x55\xba"
VERSION = 1
HEADER = struct.Struct("<4sHHQ")
SIGNATURE = struct.pack("<4sHH", MAGIC, VERSION, HEADER.size)
ENTRY = struct.Struct("<HHIQ")
ENTRY_VERSION = 0x101
ENTRY_BASE_SIZE = 64
COMPRESSED_FLAGS = 0x2000 | 0x8000
MAX_END = (1 << 63) - 1
KINDS = {1: "ptx", 2: "cubin"}
EXTENSIONS = (".fatbin",)


def entry_fits(header_size, padded_size, remaining):
    return ENTRY.size <= header_size < remaining and 0 < padded_size <= remaining - header_size


def bundle_length(read, offset, limit):
    """Find a v1 bundle whose v0x101 entries tile its declared extent."""
    if limit - offset < HEADER.size:
        return None
    magic, version, header_size, body_size = HEADER.unpack(read(offset, HEADER.size))
    end = offset + header_size + body_size
    if (magic, version, header_size) != (MAGIC, VERSION, HEADER.size) or end > limit:
        return None
    pos = offset + header_size
    while pos <= end - ENTRY.size:
        _, revision, length, padded = ENTRY.unpack(read(pos, ENTRY.size))
        if revision != ENTRY_VERSION or not entry_fits(length, padded, end - pos):
            return None
        pos += length + padded
        if pos == end:
            return end - offset
    return None
