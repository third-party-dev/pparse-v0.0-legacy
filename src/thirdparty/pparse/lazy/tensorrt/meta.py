"""TensorRT plan envelope layouts documented in FORMAT-tensorrt.md."""

import json
import struct

from thirdparty.pparse.lib.identify import PROBE_HEAD

FTRT = b"ftrt"
PTRT = b"ptrt"
MAGICS = (FTRT, PTRT)
EXTENSIONS = (".engine", ".plan", ".trt")
FTRT_HEADER = struct.Struct("<QQ4s4s")
ENTRY = struct.Struct("<4sIQQ")
FTRT_HEADER_SIZE = 8 + FTRT_HEADER.size
FTRT_TRAILER = bytes.fromhex("99 8b 8d 8b")
PTRT_TRAILER = bytes.fromhex("8f 8b 8d 8b")
RAW_PTRT = {0: (24, 16), 0x60: (24, 12)}
NESTED_PTRT = {**RAW_PTRT, 0xEF: (20, 8), 0xF0: (20, 8)}
MAX_FILE_OFFSET = (1 << 63) - 1


def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def wrapper_object(raw):
    """Decode a UTF-8 JSON object spanning exactly the declared wrapper bytes."""
    try:
        value = json.loads(bytes(raw).decode("utf-8"), parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid TensorRT wrapper JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("TensorRT wrapper metadata must be a JSON object")
    return value


def plan_offset(head):
    if head[:4] in MAGICS:
        return 0
    if len(head) < 10:
        return None
    length, = struct.unpack_from("<i", head)
    start = 4 + length
    if length < 2 or start + 4 > len(head) or head[start:start + 4] not in MAGICS:
        return None
    try:
        wrapper_object(head[4:start])
    except ValueError:
        return None
    return start


def directory_fits(count, size):
    return 0 < count <= (size - FTRT_HEADER_SIZE) // ENTRY.size


def section_fits(offset, length, directory_end, size):
    return directory_end <= offset <= size and 0 < length <= size - offset


def aligned(offset):
    return (offset + 7) & ~7


def ptrt_header(raw, revision, size, layouts):
    header_size, size_offset = layouts[revision]
    body_size, = struct.unpack_from("<Q", raw, size_offset)
    words = {
        f"word_at_{offset}": struct.unpack_from("<I", raw, offset)[0]
        for offset in range(8, header_size, 4)
        if offset not in (size_offset, size_offset + 4)
    }
    return {
        "magic": "ptrt",
        "serialization_revision": revision,
        "body_size": body_size,
        "size": size,
        **words,
    }


def pe_cuda_sections(read, length):
    """Return CUDA section ranges if the x86-64 PE32+ image spans NAEL."""
    if length < 64:
        return None
    dos = read(0, 64)
    if dos[:2] != b"MZ":
        return None
    pe_offset, = struct.unpack_from("<I", dos, 60)
    if not 64 <= pe_offset <= length - 24:
        return None
    header = read(pe_offset, 24)
    signature, machine, count = struct.unpack_from("<4sHH", header)
    if signature != b"PE\x00\x00" or machine != 0x8664 or not count:
        return None
    optional_size, = struct.unpack_from("<H", header, 20)
    table_length = optional_size + count * 40
    table_end = pe_offset + 24 + table_length
    if optional_size < 152 or table_length > PROBE_HEAD or table_end > length:
        return None
    table = read(pe_offset + 24, table_length)
    optional_magic, = struct.unpack_from("<H", table)
    directories, = struct.unpack_from("<I", table, 108)
    headers_size, = struct.unpack_from("<I", table, 60)
    if optional_magic != 0x20B or directories < 5 or not table_end <= headers_size <= length:
        return None
    sections, cuda = [], []
    for index in range(count):
        name, virtual_size, _, size, start = struct.unpack_from("<8sIIII", table, optional_size + index * 40)
        if size:
            sections.append((start, start + size))
            if name == b".nv_fatb":
                cuda.append((start, min(size, virtual_size or size)))
    end = headers_size
    for start, stop in sorted(sections):
        if start < end or stop > length:
            return None
        end = stop
    cert_offset, cert_size = struct.unpack_from("<II", table, 144)
    if cert_size == 0:
        return cuda if cert_offset == 0 and end == length else None
    if cert_offset != end or cert_size < 8 or cert_offset + cert_size != length:
        return None
    record_size, revision, kind = struct.unpack("<IHH", read(cert_offset, 8))
    return cuda if record_size == cert_size and revision == 0x0200 and kind == 2 else None
