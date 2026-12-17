"""Constants of Samsung .nnc files: NNC3 wrapper, ENNC FlatBuffer and NCP program.

Offsets, versions and evidence levels: ``docs/formats/FORMAT-nnc.md``. NCP v29 is inferred from two files.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

WRAPPER_MAGIC = b"NNC3"
IDENTIFIER = b"ENNC"
# magic, version, flatbuffer_offset, pad, flatbuffer_size, section_count, pad
WRAPPER = struct.Struct("<4sIIIQII")
# index, pad, offset (from the FlatBuffer), size
SECTION = struct.Struct("<IIQQ")
FLATBUFFER_OFFSET = 0x1000
MAX_SECTIONS = 16  # 1 or 3 seen
SECTION_NAMES = ("npu_binary.ncp", "weight_binary.bin", "bias_binary.bin")

SCHEMA_OPTIONS = {"pkg_namespace": "thirdparty.pparse.data", "relative_path": "fbs/ennc/schema.json"}
NCP_TENSOR = "NPU_BINARY"

NCP_MAGIC = 0x0C0FFEE0
NCP_END_MAGIC = 0xC0DEC0DE
# magic, hdr_version, hdr_size, intrinsic_version, abi_version (common to every version)
NCP_PREFIX = struct.Struct("<5I")

MAX_VECTOR_BYTES = 4 * 1024 * 1024
# A gap longer than this is not read to prove it is zero padding.
MAX_PADDING_CHECK = 16 * 1024 * 1024


@dataclass(frozen=True)
class NcpLayout:
    header_size: int
    body_field: int  # body_offset, body_size follows
    model_name: tuple[int, int]  # offset, width
    build_strings: tuple[tuple[int, int], ...]
    # name -> (offset field, count field or None, record size)
    vectors: dict[str, tuple[int, int | None, int]]
    address: tuple[int, int]  # byte offsets of m_addr and size in an address record
    group: tuple[int, int]  # byte offsets of isa offset and size in a group record
    memory_address_index: int  # byte offset in a memory record
    memory_data: dict[int, str]  # memory type -> region name


_V27_VECTORS = {
    "address": (0x40, 0x44, 16), "memory": (0x48, 0x4C, 36), "pwrest": (0x50, 0x54, 16),
    "interruption": (0x58, 0x5C, 28), "group": (0x60, 0x64, 68), "thread": (0x68, 0x6C, 28),
    "constant": (0x70, 0x74, 12), "cu": (0x78, 0x7C, 16), "ntc": (0x80, None, 4), "llc": (0xA4, 0xA8, 16),
}


def _directory(base: int, entries: dict[int, tuple[str, int]]) -> dict[str, tuple[int, int, int]]:
    """14 x (version, offset, count) from ``base``; ``entries`` maps entry number -> (name, record size)."""
    return {name: (base + 12 * i + 4, base + 12 * i + 8, size) for i, (name, size) in entries.items()}


_V28_VECTORS = _directory(0x180, dict(enumerate((
    ("address", 16), ("memory", 104), ("group", 60), ("thread", 24), ("interruption", 28),
    ("descriptor", 20), ("kernel", 72), ("pwrest", 16), ("llc", 16),
))))
_V29_VECTORS = _directory(0x1D4, {
    0: ("address", 24), 1: ("memory", 104), 2: ("group", 68), 3: ("thread", 72), 4: ("interruption", 28),
    7: ("llc", 16),
})

_V28_DATA = {7: "cucode", 8: "weight", 9: "cdata"}

NCP_LAYOUTS = {
    27: NcpLayout(0x1B0, 0x88, (0x14, 20), (), _V27_VECTORS, (4, 12), (0x3C, 0x40), 0x20,
                  {7: "weight", 10: "cdata", 13: "cucode"}),
    28: NcpLayout(0x22C, 0x7C, (0x14, 64), ((0x158, 40),), _V28_VECTORS, (4, 12), (0x1C, 0x24), 0x54, _V28_DATA),
    29: NcpLayout(0x280, 0xCC, (0x64, 64), ((0x14, 40), (0x3C, 40)), _V29_VECTORS, (4, 0x14), (0x24, 0x2C), 0x54,
                  _V28_DATA),
}
