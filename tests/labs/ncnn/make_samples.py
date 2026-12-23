"""Write the ncnn test model: one graph as text and binary, and weights using every storage form.

``python make_samples.py tests/data/ncnn``. Layout facts: ncnn ``src/modelbin.cpp``, ``src/paramdict.cpp``
and ``src/net.cpp`` (see docs/formats/FORMAT-ncnn.md); no ncnn code is run.
"""

import struct
import sys
from pathlib import Path

F32, F32_SCALED, F16, BF16, I8, PALETTE = 0, 0x0002C056, 0x01306B47, 0x01348B83, 0x000D4B38, 0x01020304
IDS = dict(Input=16, Convolution=6, ReLU=26, ConvolutionDepthWise=42, PReLU=23, Split=33, BinaryOp=40, InnerProduct=15,
           LSTM=39, MemoryData=19, Gemm=74, Custom=256)

# (type, name, inputs, outputs, params); a float must be spelled as one
LAYERS = [
    ("Input", "in", [], ["data"], {0: 8, 1: 8, 2: 3, 30: [3, 8, 8, 3]}),
    ("Convolution", "conv1", ["data"], ["c1"], {0: 4, 1: 3, 5: 1, 6: 108}),
    ("ReLU", "relu", ["c1"], ["r1"], {0: 0.25}),
    ("Convolution", "conv2", ["r1"], ["c2"], {0: 5, 1: 1, 5: 1, 6: 20, 9: 2, 10: [0.5]}),
    ("Convolution", "conv3", ["c2"], ["c3"], {0: 3, 1: 1, 6: 15}),
    ("Split", "split", ["c3"], ["s0", "s1"], {30: [3, 6, 6, 3, 3, 6, 6, 3]}),
    ("ConvolutionDepthWise", "dw", ["s0"], ["d"], {0: 3, 1: 1, 6: 3, 7: 3, 8: 101}),
    ("BinaryOp", "add", ["d", "s1"], ["a"], {0: 0}),
    ("Convolution", "conv4", ["a"], ["c4"], {0: 2, 1: 1, 6: 6}),
    ("Custom", "mine", ["c4"], ["m"], {3: "hello"}),
    ("PReLU", "prelu", ["m"], ["p"], {0: 2}),
    ("InnerProduct", "fc", ["p"], ["f"], {0: 3, 1: 1, 2: 6, 8: 2}),
    ("LSTM", "lstm", ["f"], ["l"], {0: 2, 1: 24, 2: 0}),
    ("MemoryData", "mem", [], ["k"], {0: 3, 1: 2}),
    ("Gemm", "gemm", ["l"], ["out"], {3: 1, 5: 1, 6: 1, 8: 2, 9: 5, 10: 4, 18: 410}),
]


def ramp(count, start=0.0):
    return [start + i * 0.5 for i in range(count)]


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


def pad(raw):
    return raw + b"\xaa" * (-len(raw) % 4)  # not zero, so a reader that takes padding for data is caught


def flagged(tag, values):
    head = struct.pack("<I", tag)
    if tag in (F32, F32_SCALED):
        return head + f32(values)
    if tag == F16:
        return head + pad(struct.pack(f"<{len(values)}e", *values))
    if tag == BF16:
        return head + pad(b"".join(struct.pack("<f", v)[2:] for v in values))
    if tag == I8:
        return head + pad(struct.pack(f"<{len(values)}b", *(int(v) for v in values)))
    return head + f32(ramp(256)) + pad(bytes(int(v * 2) for v in values))


def weights():
    return b"".join([
        flagged(F32, ramp(108)), f32(ramp(4, 1)),
        flagged(F16, ramp(20)), f32(ramp(5, 2)),
        flagged(BF16, ramp(15)),
        flagged(I8, range(3)), f32(ramp(3, 3)), f32([4.0]), f32([5.0]),
        flagged(PALETTE, ramp(6)),
        f32(ramp(2, 6)),
        flagged(I8, range(6)), f32(ramp(3, 7)), f32(ramp(3, 8)), f32([9.0]),
        flagged(F32, ramp(24)), flagged(F32, ramp(8)), flagged(F32_SCALED, ramp(16)),
        f32(ramp(6, 10)),
        # Gemm 410: 4-bit rows, no flag; then C, one scale per row and block, and the input scales
        pad(bytes(range(6))), flagged(F32, ramp(2)), f32(ramp(2, 11)), f32(ramp(5, 12)),
    ])  # fmt: skip


def text():
    lines = ["7767517", f"{len(LAYERS)} {len(blobs())}"]
    for kind, name, inputs, outputs, params in LAYERS:
        words = [f"{kind:<24} {name:<12} {len(inputs)} {len(outputs)}", *inputs, *outputs]
        for key, value in params.items():
            if isinstance(value, list):
                words.append(f"{-23300 - key}={len(value)}," + ",".join(map(str, value)))
            else:
                words.append(f"{key}={value}")
        lines.append(" ".join(words))
    return ("\n".join(lines) + "\n").encode()


def blobs():
    return [blob for layer in LAYERS for blob in layer[3]]


def word(value):
    return struct.pack("<f" if isinstance(value, float) else "<i", value)


def binary():
    index = {blob: i for i, blob in enumerate(blobs())}
    out = struct.pack("<iii", 7767517, len(LAYERS), len(index))
    for kind, _name, inputs, outputs, params in LAYERS:
        out += struct.pack("<iii", IDS[kind], len(inputs), len(outputs))
        out += b"".join(struct.pack("<i", index[blob]) for blob in [*inputs, *outputs])
        for key, value in params.items():
            if isinstance(value, list):
                out += struct.pack("<ii", -23300 - key, len(value)) + b"".join(map(word, value))
            elif isinstance(value, str):
                out += struct.pack("<ii", -23400 - key, len(value)) + value.encode() + bytes(-len(value) % 4)
            else:
                out += struct.pack("<i", key) + word(value)
        out += struct.pack("<i", -233)
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    (target / "tiny.param").write_bytes(text())
    (target / "tiny.param.bin").write_bytes(binary())
    (target / "tiny.bin").write_bytes(weights())
