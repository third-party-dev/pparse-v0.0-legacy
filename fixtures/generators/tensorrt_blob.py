"""A TensorRT plan of revision 0 whose weights and kernels are filled in, written by hand (no TensorRT): ``python3 tensorrt_blob.py DIRECTORY``
writes tensorrt/blob.trt (yannt-1b9.5). The records are those of the plans that were studied; tagged.trt has the same without the numbers.

- ``zero`` is a constant, one F32 of the blob: 0.5.
- ``conv`` reads ``x`` [1, 2, 4, 4], I8 with the scale 0.5, and writes ``y`` [1, 4, 4, 4], I8 with the scales 1, 2, 3 and 4. Its kernel is I8
  [4, 2, 1, 1], stored in 32 x 32 bytes, its bias F32 [4] (1, -2, 3, -4). What the blob has for the outputs of the kernel is 0.125, 0.25, 0.5
  and 1: its scales times that of the input.
- ``left`` and ``right`` each write half of ``joined`` [1, 4], and ``read`` reads the second half of it.
- After the layers there are three kernels: an ELF image (fixtures/elf/tiny.so), a name with a bundle of GPU code
  (fixtures/cuda_fatbin/tiny.fatbin) and a name alone."""

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
U8, I8, I32, U64, I64, BOOL, F32, CHAR = 0x8002, 0x8003, 0x8007, 0x8008, 0x8009, 0x800A, 0x800B, 0x800C
FORMS = {U8: "B", I8: "b", I32: "i", U64: "Q", I64: "q", BOOL: "?", F32: "f", CHAR: "B"}


def opened(tag):
    return struct.pack("<HH", tag, 1)


def closed(tag):
    return struct.pack("<H", ~tag & 0xFFFF)


def one(tag, v):
    return opened(tag) + struct.pack("<" + FORMS[tag], v)


def head(tag, count):
    return struct.pack("<HHHQ", 0x8001, tag, 1, count)


def numbers(tag, vs):
    return head(tag, len(vs)) + struct.pack("<%d%s" % (len(vs), FORMS[tag]), *vs)


def text(s):
    return opened(0x8018) + struct.pack("<Q", len(s)) + numbers(CHAR, s.encode())


def record(tag, *parts):
    return opened(tag) + b"".join(parts) + closed(tag)


def records(tag, rows):
    """An array of records: they have no tags of their own."""
    return head(tag, len(rows)) + b"".join(b"".join(r) + closed(tag) for r in rows)


def ints(*vs):
    return record(0x8011, one(I32, len(vs)), numbers(I32, vs))


def vector(count, offset):
    return record(0x8068, one(I32, 0), one(I64, count), record(0x804E, one(I64, offset)))


def tensor(name, offset, shape, scales=None):
    s = [one(BOOL, False)] if scales is None else [one(BOOL, True), vector(*scales), vector(*scales)]
    return [text(name), ints(*offset), ints(*shape), record(0x804F, *s)]


def piece(size, offset):
    return [one(U64, size), record(0x804E, one(I64, offset))]


def kind(code, count, name):
    return record(0x803C, one(I32, code), one(I64, count), text(name), one(I32, -1))


def laid(shape, code):
    return record(0x80C5, record(0x80C6, ints(*[0] * len(shape)), ints(*shape), ints(*shape), ints(*shape), one(I8, code), one(I32, 0), one(I8, 1)))


def layer(tag, inputs, outputs, name, *rest):
    return record(tag, one(U64, len(inputs)), records(0x806C, inputs), one(U64, len(outputs)), records(0x806C, outputs), text(name), record(0x800F, one(I32, 0), one(U64, 0), one(I32, -1), *rest))


def blob():
    b = bytearray(2048)
    b[0:4] = struct.pack("<f", 0.5)
    for k in range(4):  # [C/32, R, S, K, C % 32], with the 32 outputs in the order of their bits 2, 1, 4, 3, 0
        for c in range(2):
            b[64 + ((k >> 1 & 3) * 8 + (k & 1)) * 32 + c] = (k * 10 + c + 1) & 0xFF
    b[1088:1104] = struct.pack("<4f", 1, -2, 3, -4)
    b[1216:1232] = struct.pack("<4f", 0.125, 0.25, 0.5, 1)
    b[1344:1348] = struct.pack("<f", 0.5)
    b[1408:1424] = struct.pack("<4f", 1, 2, 3, 4)
    return bytes(b)


def named(name, code):
    return name.encode().ljust(1024, b"\0") + code


def plan():
    fixtures = os.path.join(HERE, "..")
    with open(os.path.join(fixtures, "elf", "tiny.so"), "rb") as f:
        elf = f.read()
    with open(os.path.join(fixtures, "cuda_fatbin", "tiny.fatbin"), "rb") as f:
        fatbin = f.read()
    weights, x, y = blob(), (1, 1344), (4, 1408)
    layers = [
        layer(0x808C, [], [tensor("value", [], [])], "zero", record(0x803F, kind(0, 1, "half"), ints()), record(0x8069, *piece(4, 0))),
        layer(0x8094, [tensor("x", [0] * 4, [1, 2, 4, 4], x)], [tensor("y", [0] * 4, [1, 4, 4, 4], y)], "conv",
              record(0x8061, ints(1, 1), record(0x802F, one(I32, 0), kind(2, 8, ""), kind(0, 4, "conv.bias"))),
              record(0x80C3, *[records(0x8069, [piece(*p)] if p else []) for p in ((1024, 64), (128, 1088), (128, 1216), None, None)]),
              record(0x80C4, laid([1, 2, 4, 4], 5), laid([4, 2, 1, 1], 5), laid([1, 4, 4, 4], 5))),
        layer(0x8089, [tensor("y", [0] * 4, [1, 4, 4, 4], y)], [tensor("joined", [0, 0], [1, 2])], "left"),
        layer(0x8089, [tensor("y", [0] * 4, [1, 4, 4, 4], y)], [tensor("joined", [0, 2], [1, 2])], "right"),
        layer(0x808A, [tensor("joined", [0, 2], [1, 2])], [tensor("out", [0, 0], [1, 2])], "read"),
    ]
    kernels = [numbers(U8, elf), numbers(U8, named("made_up_kernel", fatbin)), numbers(U8, named("kernel_of_the_library", bytes(8)))]
    stream = record(0x80BB, one(I64, len(weights)) + weights, *layers, *[record(0x80D0, k) for k in kernels])
    stream += opened(0x8006) + bytes.fromhex("8f8b8d8b")  # ptrt, inverted
    return b"ptrt" + struct.pack("<IQQ", 0, 0xE4, len(stream)) + stream


if __name__ == "__main__":
    out = os.path.join(sys.argv[1], "tensorrt")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "blob.trt"), "wb") as f:
        f.write(plan())
