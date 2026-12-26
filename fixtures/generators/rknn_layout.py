"""An RKNN model whose weight is stored in a layout of the NPU, written by hand (no rknn-toolkit2): ``python3 rknn_layout.py DIRECTORY``
writes rknn/npu-layout.rknn (yannt-jtxy).

One Conv reads ``input`` [1, 3, 4, 4] F16 and a weight of logical shape [3, 3, 1, 1] F16 whose values are their flat index plus one (1 to 9),
stored as the physical shape [1, 1, 1, 1, 3, 8] in layout 65: the input channels in blocks of 8, padded with zeros. That is how rknn-toolkit2
2.3.2 stores the weight of a convolution that reads an image on the RK3588 (docs/processes/rknn-layouts.md). The root says compiler
2.3.2+synthetic and target RK3588."""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures_tflite import FB, string, table, tables, u8, u32, vec  # noqa: E402

LOGICAL, PHYSICAL = [3, 3, 1, 1], [1, 1, 1, 1, 3, 8]


def f16(x):
    return struct.pack("<e", x)


def physical_bytes():
    out = bytearray(2 * 24)
    for k in range(3):
        for c in range(3):
            flat = k * 3 + c
            # K1, C1, R0, R1 are all 0: the element is at K2 * 8 + C2.
            out[2 * (k * 8 + c) : 2 * (k * 8 + c) + 2] = f16(flat + 1)
    return bytes(out)


def tensor(name, dtype, kind, shape, physical=None, section=0, layout=0):
    fields = {0: u8(dtype), 1: u8(layout), 2: u8(kind), 4: vec("I", shape), 5: string(name), 18: u32(section)}
    if physical:
        fields[3] = vec("I", physical)
    return table(fields)


def model():
    graph = table({
        0: tables([tensor("input", 10, 1, [1, 3, 4, 4]), tensor("weight", 10, 4, LOGICAL, PHYSICAL, 1, 65), tensor("output", 10, 2, [1, 3, 4, 4])]),
        1: tables([table({1: string("Conv"), 2: string("conv"), 4: vec("i", [0, 1]), 5: vec("i", [2])})]),
        2: vec("i", [0]),
        3: vec("i", [2]),
    })
    root = {0: u32(6), 1: string("RKNPU"), 2: tables([graph]), 7: string("2.3.2+synthetic"), 8: string("RK3588"), 9: string("ONNX"),
            20: tables([table({0: vec("bytes", b"")}), table({0: vec("bytes", physical_bytes())})])}
    payload = FB().build(root, b"RKNN")
    payload += bytes(-len(payload) % 8)
    meta = b'{"version":"synthetic","target_platform":["rk3588"]}'
    return b"RKNN" + struct.pack("<IQQ", 0, 6, len(payload)) + bytes(40) + payload + struct.pack("<Q", len(meta)) + meta


def main(directory):
    os.makedirs(os.path.join(directory, "rknn"), exist_ok=True)
    with open(os.path.join(directory, "rknn", "npu-layout.rknn"), "wb") as f:
        f.write(model())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
