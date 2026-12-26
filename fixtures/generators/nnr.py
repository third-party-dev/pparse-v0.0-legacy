"""NNR streams (ISO/IEC 15938-17) with what the samples of NNCodec do not have: units in parts, values that are not packed, topologies.

The packed values are the block of ``block_bn.nnc``, which NNCodec wrote (tests/data/nnr in the current pparse, read only).
"""

import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "..", "..", "..", "thirdparty_pparse", "tests", "data", "nnr")
STR, MPS, LPS, TPL, QNT, NDU, AGG = range(7)
INT, FLOAT, RAW, BLOCK = range(4)


class Bits:
    def __init__(self):
        self.bits = []

    def u(self, n, value):
        self.bits += [value >> i & 1 for i in range(n - 1, -1, -1)]
        return self

    def ue(self, k, value):
        while value >= 1 << k:
            self.u(1, 0)
            value -= 1 << k
            k += 1
        return self.u(1, 1).u(k, value)

    def align(self):
        self.u(1, 1)
        return self.u(-len(self.bits) % 8, 0)

    def string(self, text):
        for b in text.encode() + b"\0":
            self.u(8, b)
        return self

    def bytes(self):
        bits = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8))


def unit(kind, body=b"", part=None):
    head = bytes([kind << 2 | (2 if part is None else 1)]) + (b"" if part is None else bytes([part]))
    size = 2 + len(head) + len(body)
    return (struct.pack(">H", size) if size < 32768 else struct.pack(">I", 1 << 31 | size + 2)) + head + body


def parameters(flags=0, step=(2, 0)):
    b = Bits().u(5, flags).u(3, 1 if step else 0).u(1, 0).u(7, 0)
    if step:
        b.u(3, step[0]).u(13, step[1] & 8191)
    return unit(MPS, b.align().bytes())


def start(profile=0):
    return unit(STR, bytes([profile]))


def header(name, dims, payload=RAW):
    b = Bits().u(5, payload).u(1, 0).u(1, 0).u(1, 1).string(name)
    if payload == FLOAT:
        b.u(1, 0)
    if payload != RAW:
        b.u(1, 0)
    b.u(1, dims is not None).u(1, 0).u(4, 0)
    if dims is not None:
        b.ue(1, len(dims))
        for d in dims:
            b.ue(7, d)
        if len(dims) > 1:
            b.u(4, 0)
    return b.align().bytes()


def split(head, payload, n):
    size = -(-len(payload) // n)
    return b"".join(unit(NDU, head + payload[i * size : (i + 1) * size], n - i) for i in range(n))


def units(data):
    at = 0
    while at < len(data):
        n = 4 if data[at] & 128 else 2
        size = int.from_bytes(data[at : at + n], "big") & (1 << 8 * n - 1) - 1
        yield data[at : at + size]
        at += size


def topology(format, body, compression=0):
    return unit(TPL, bytes([format, compression]) + body)


def floats(*v):
    return struct.pack("<%df" % len(v), *v)


#: Length of the header of the block in block_bn.nnc without the three bytes that all units begin with.
BLOCK_HEAD = 76


def parts():
    with open(os.path.join(SAMPLES, "block_bn.nnc"), "rb") as f:
        first, second, *rest = units(f.read())
    block = next(u for u in rest if u[2] >> 2 == NDU)[3:]
    with open(os.path.join(HERE, "..", "plain.onnx"), "rb") as f:
        onnx = f.read()
    names = Bits().ue(7, 1).align().string("raw").string("split").string("c.weight").bytes()
    out = [first, second, topology(2, onnx), topology(6, names), unit(QNT, b"\x01\x02")]
    out += [unit(NDU, header("raw", [2, 3]) + floats(*range(6))), split(header("split", [5]), floats(5, 6, 7, 8, 9), 3)]
    out += [split(block[:BLOCK_HEAD], block[BLOCK_HEAD:], 4), unit(NDU, header("later", None, FLOAT) + b"\x12\x34"), unit(NDU, header("empty", [0, 4]))]
    return b"".join(out)


if __name__ == "__main__":
    with open(os.path.join(HERE, "..", "parts.nnc"), "wb") as f:
        f.write(parts())
