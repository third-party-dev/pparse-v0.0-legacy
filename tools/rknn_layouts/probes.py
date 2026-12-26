"""Probe models for the layouts of RKNN weights: ONNX files whose weights say where each number was (yannt-jtxy).

    python3 probes.py OUT_DIR [--dtype f16|int8] [--quick]

Every weight holds "digits" of its own flat index: the probe ``NAME.d0.onnx`` has the index modulo the base plus one, ``NAME.d1.onnx`` the
index divided by the base, modulo it, plus one, and so on until the base to the number of digits covers the tensor. Zero never occurs, so a
zero in the stored bytes is padding. The base is 2000 for F16 (exact integers) and 250 for INT8, where the quantization keeps the digits apart.
One file per (operator, shape, digit); probes.json lists them. The large kernels are made for a few of the sizes only."""

import argparse
import itertools
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "probes"))
import onnx_writer as w  # noqa: E402

CHANNELS = [1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65]
QUICK = [1, 3, 4, 17, 33]
KERNELS = [1, 3, 5, 7]
BASE = {"f16": 2000, "int8": 250}


def digits(count, base):
    return max(1, math.ceil(math.log(count, base))) if count > 1 else 1


def weights(shape, digit, base):
    n = math.prod(shape)
    return [(i // base**digit) % base + 1 for i in range(n)]


def conv(k, c, kh, group=1):
    shape = [k, c // group, kh, kh]
    return "depthwise" if group > 1 else "conv", shape, lambda wname: ([w.node("Conv", ["x", wname], ["y"], name="conv", kernel_shape=[kh, kh], pads=[kh // 2] * 4, group=group)],
                                        [w.value("x", w.FLOAT, [1, c, 8, 8])], [w.value("y", w.FLOAT, [1, k, 8, 8])])


def matmul(k, c):
    shape = [c, k]
    return "matmul", shape, lambda wname: ([w.node("MatMul", ["x", wname], ["y"], name="fc")], [w.value("x", w.FLOAT, [1, c])], [w.value("y", w.FLOAT, [1, k])])


def deconv(k, c, kh, group=1):
    shape = [c, k // group, kh, kh]
    kind = "deconv" if group == 1 else "depthwise-deconv"
    return kind, shape, lambda wname: ([w.node("ConvTranspose", ["x", wname], ["y"], name="deconv", kernel_shape=[kh, kh], group=group)],
                                       [w.value("x", w.FLOAT, [1, c, 8, 8])], [w.value("y", w.FLOAT, [1, k, 8 + kh - 1, 8 + kh - 1])])


def matrix(quick):
    sizes = QUICK if quick else CHANNELS
    for k, c in itertools.product(sizes, sizes):
        yield conv(k, c, 1)
        if k in QUICK or c in QUICK:
            yield conv(k, c, 3)
        if k in QUICK[1:] and c in QUICK[1:]:
            yield matmul(k, c)
            for kh in [] if quick else KERNELS[2:]:
                yield conv(k, c, kh)
    for c in sizes[1:]:
        for kh in [3] if quick else [3, 5]:
            yield conv(c, c, kh, group=c)  # depthwise
        yield deconv(c, c, 3, group=c)
    for k, c in itertools.product(QUICK, QUICK):
        yield deconv(k, c, 3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("--dtype", choices=sorted(BASE), default="f16")
    p.add_argument("--quick", action="store_true", help="a few shapes only, to try the chain")
    o = p.parse_args(argv)
    os.makedirs(o.out, exist_ok=True)
    base, listed = BASE[o.dtype], []
    for kind, shape, build in matrix(o.quick):
        name = "%s_%s" % (kind, "x".join(map(str, shape)))
        for d in range(digits(math.prod(shape), base)):
            nodes, inputs, outputs = build("weight")
            raw = struct.pack("<%df" % math.prod(shape), *weights(shape, d, base))
            data = w.model(nodes, inputs, outputs, [w.initializer("weight", w.FLOAT, shape, raw)])
            file = "%s.d%d.onnx" % (name, d)
            with open(os.path.join(o.out, file), "wb") as f:
                f.write(data)
            size = [1, shape[0]] if kind == "matmul" else [1, shape[1] if kind == "conv" else shape[0], 8, 8]
            listed.append({"file": file, "operator": kind, "shape": shape, "input": size, "digit": d, "base": base, "dtype": o.dtype})
    with open(os.path.join(o.out, "probes.json"), "w") as f:
        json.dump(listed, f, indent=1)
    print("%d probe files in %s" % (len(listed), o.out))


if __name__ == "__main__":
    main()
