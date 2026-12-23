"""Hand-written files with the two Cambricon layouts; the compiled code is filler."""

import struct

VERSION = b"cambricon_offlineV1.01.001.170918.1e87ec5"
NAME = b"net.cambricon"


def table(segments, base=0x10000):
    out, address = b"", base
    for group in segments:
        out += struct.pack("<Q", len(group))
        for raw in group:
            out += struct.pack("<QQ", address, len(raw))
            address = -(-(address + len(raw)) // 256) * 256
    return out


def text(data=(b"\x01" * 32, b"\x02" * 300, b"\x03" * 64), code=(b"\x51\x2a" * 40, b"\x51\xed" * 40)):
    head = VERSION.ljust(0x95, b"\0") + struct.pack("<I", 1)
    head += struct.pack("<5I2Q", 1, 1, 3, 16, 24, 0x2000, 0x4000) + struct.pack("<5I2Q", 1, 1, 3, 48, 72, 0x4000, 0x9000)
    return head + b"\x07" * 61 + table((data, code)) + b"".join(data) + b"".join(code)


def tensor(*dims):
    return struct.pack(f"<QII{len(dims)}I6I", 40 + 4 * len(dims), 0x14260609, len(dims), *dims, 0, 1, 49, 0, 0, 1)


def function(name=b"subnet0", inputs=((4, 128, 64, 3),), outputs=((4, 128),), code=b"\x91\x18\xa7\x13" * 20):
    blob = b"hdxf" + code + b"ZLYF"
    out = struct.pack("<Q", len(blob)) + blob
    for group in (inputs, outputs):
        out += struct.pack("<I", len(group)) + b"".join(tensor(*dims) for dims in group)
    out += struct.pack("<I", len(name)) + name
    return out + b"\0" * (-len(out) % 4)


def binary(functions=None):
    functions = [function(), function(b"subnet12", ((1, 2), (3,)), ())] if functions is None else functions
    body = b"wfcs" + bytes(12) + struct.pack("<I", len(functions)) + b"".join(functions) + b"CDHB"
    head = b"\x7fMEF" + struct.pack("<3I", 0x1E031414, 1, len(NAME)) + NAME
    return head.ljust(0x424, b"\x55") + struct.pack("<QQ", 0x434, len(body)) + body
