"""Tiny KModel V3 to V7 files written from the official struct layouts (docs/formats/FORMAT-kmodel.md).

``python make_samples.py tests/data/kmodel``
"""

import struct
import sys
from pathlib import Path


def u32(*values):
    return struct.pack(f"<{len(values)}I", *values)


def f32(*values):
    return struct.pack(f"<{len(values)}f", *values)


def v3():
    # One FULLY_CONNECTED (2 -> 3) then a SOFTMAX.
    dense = u32(0, 0, 64, 2, 3, 1) + f32(*range(6)) + f32(7, 8, 9)
    softmax = u32(0, 64, 128, 3)
    head = u32(3, 0, 0, 2, 0, 256, 1) + u32(128, 12)
    return head + u32(18, len(dense)) + u32(15, len(softmax)) + dense + softmax


def v4():
    constants = f32(1, 2, 3, 4)
    const, main_in, main_out = (0, 0, 0, 16), (1, 0, 0, 16), (1, 0, 16, 8)
    matmul = u32(*main_in, *const, *main_out, 1, 2, 2) + f32(-1, 1, 0.5, 0.25)
    copy = u32(*main_out, 1, 0, 24, 8)
    head = b"LDMK" + u32(4, 0, 0, len(constants), 32, 2, 1, 1, 0)
    io = u32(*main_in) + u32(1, 1, 1, 4) + u32(1, 0, 24, 8)
    return head + io + constants + u32(4, len(matmul)) + u32(9, len(copy)) + matmul + copy


def pad8(data):
    return data + bytes(-len(data) % 8)


def modular(version):
    text = bytes(range(10))
    sections = [(b".rdata", b"R" * 8), (b".text", text)]
    if version == 5:
        ranges = lambda loc, start: struct.pack("<2BH2I", loc, 9, 0, start, 16) + u32(2, 1, 4)
        body = ranges(0, 0) + ranges(1, 0)
        function = pad8(u32(32, 0, 16, 16, 1, 1, 0, len(text)) + body)
        function = function[:4] + u32(len(function)) + function[8:]
    elif version == 6:
        function = u32(1, 0, len(text), 32, 0, 0) + bytes(8)
    else:
        function = struct.pack("<2I3Q", 1, 0, 0, len(text), 40) + bytes(8)
    blob = function
    for name, data in sections:
        name = name.ljust(16, b"\0")
        if version == 5:
            header = name + u32(0, 0, len(data), 0)
        elif version == 6:
            header = name + u32(0, len(data) + 40, 0, len(data), len(data), 0)
        else:
            header = name + struct.pack("<2I4Q", 0, 0, len(data) + 56, 0, len(data), len(data))
        blob = pad8(blob + header + data)
    kind = b"stackvm".ljust(16, b"\0")
    if version == 5:
        pools = struct.pack("<B3xI", 2, 8) + struct.pack("<B3xI", 3, 64)
        module = kind + u32(1, 48, 48 + len(pools) + len(blob), 2, 0, 2, 1, 0) + pools + blob
        return b"LDMK" + u32(5, 32, 0, 8, 1, 0, 0) + module
    if version == 6:
        module = kind + u32(1, 32 + len(blob), 2, 1) + blob
    else:
        module = kind + u32(1, 2, 1, 0) + struct.pack("<Q", 40 + len(blob)) + blob
    return b"LDMK" + u32(version, 0, 8, 1, 0, 0, 0) + module


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for version, data in ((3, v3()), (4, v4()), (5, modular(5)), (6, modular(6)), (7, modular(7))):
        (out / f"v{version}.kmodel").write_bytes(data)
