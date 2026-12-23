"""Hand-written files with the two Cambricon layouts; the compiled code is filler. The binary one follows CNRT 4.10's reader."""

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
    head += struct.pack("<5I2Q", 1, 1, 3, 16, 24, 0x2000, 0x4000) + struct.pack(
        "<5I2Q", 1, 1, 3, 48, 72, 0x4000, 0x9000
    )
    return head + b"\x07" * 61 + table((data, code)) + b"".join(data) + b"".join(code)


VERSION_B = bytes((20, 20, 3, 30))
OLD_VERSION_B = bytes((20, 19, 1, 10))


def tensor(*dims, name=b"", ident=1, kind=0x13, order=0x231, scale=0.5):
    body = (
        struct.pack(f"<Ii{len(dims)}ii", 0x14260609, len(dims), *dims, len(name))
        + name
        + struct.pack("<4if", ident, kind, order, 0, scale)
    )
    return struct.pack("<Q", 8 + len(body)) + body


def kernel(name=b"subnet013", parallelism=4, code=b"\x91\x18\xa7\x13" * 20):
    """``hdxf``, last section id, size, the kernel header section (id 2) and its name, then filler for the other sections."""
    header = struct.pack("<Ii5iIQQQ", 0x38, 2, 3, 4, 6, parallelism, len(name), 0, 0x7F8F00001000, parallelism, 1)
    body = header + name + bytes((len(name) + 4) // 4 * 4 - len(name)) + code + b"ZLYF"
    return b"hdxf" + struct.pack("<IQ", 13, 16 + len(body)) + body


def graph(name=b"subnet0", inputs=((4, 128, 64, 3),), outputs=((4, 128),), kernels=None, names=(), cache=0):
    kernels = [kernel()] if kernels is None else kernels
    out = struct.pack("<i", len(kernels)) + b"".join(struct.pack("<Q", len(k)) + k for k in kernels)
    for group in (inputs, outputs):
        out += struct.pack("<i", len(group))
        for index, dims in enumerate(group):
            out += tensor(*dims, name=names[index] if index < len(names) else b"", ident=index + 1)
    out += struct.pack("<i", len(name)) + name + bytes((cache,)) + b"CDHB"
    return b"wfcs" + struct.pack("<IQ", 1, 16 + len(out)) + out


def binary(functions=None, level=15, version=VERSION_B):
    """Header, extension (unless the version is older than it), the function table, the functions back to back."""
    if functions is None:
        functions = [
            graph(),
            graph(
                b"subnet12", ((1, 2), (3,)), (), kernels=[kernel(b"subnet120"), kernel(b"k", 1)], names=(b"x",), cache=1
            ),
        ]
    head = (b"\x7fMEF" + version + struct.pack("<ii", len(functions), len(NAME)) + NAME).ljust(0x400, b"\x55")
    if version != OLD_VERSION_B:
        head += struct.pack("<iI8sII8sI", level, 40400, b"e305678", 0x10000000, 70400, b"ced9e6a", 0x10000000)
    offset, rows = len(head) + 16 * len(functions), b""
    for item in functions:
        rows += struct.pack("<QQ", offset, len(item))
        offset += len(item)
    return head + rows + b"".join(functions)
