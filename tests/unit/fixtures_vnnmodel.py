"""Hand-written VNN models: every layer type, two networks, one used target per network."""

import struct


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def strings(items):
    return struct.pack("<Q", len(items)) + b"".join(s(item) for item in items)


def halves(values):
    return struct.pack(f"<Q{len(values)}e", len(values), *values)


CONV = [3, 4, 1, 3, 0, 1, 0, 1, 1, 1, 1, 1, 1]  # 1 wide, 3 high, padded above and below

# (type, code, name, inputs, fields after the use count)
LAYERS = [
    ("InputInfo", 0, "x", [], struct.pack("<H", 0)),
    ("Conv2dInfo", 2, "conv", ["x"], struct.pack("<13HB", *CONV, 1) + halves(range(36)) + halves([1, 2, 3, 4])),
    ("ActivationInfo", 1, "leaky", ["conv"], struct.pack("<HeeH", 4, 0.2, 0, 1) + halves([])),
    ("MaxPool2dInfo", 7, "max", ["leaky"], struct.pack("<10HB", 2, 2, 0, 0, 0, 0, 2, 2, 1, 1, 0)),
    ("ConvTranspose2dInfo", 3, "up", ["max"], struct.pack("<13HB", 4, 4, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1, 4, 0) + halves([0.5] * 36) + halves([])),
    ("ElementWiseOperatorInfo", 11, "add", ["up", "leaky"], struct.pack("<H", 0)),
    ("PixelShuffleInfo", 21, "shuffle", ["add"], struct.pack("<f", 0.5)),
    ("Upsample2dInfo", 10, "resize", ["shuffle"], struct.pack("<ffBH", 2, 2, 0, 0)),
    ("ConcatenateInfo", 12, "cat", ["resize", "add"], struct.pack("<H", 1)),
    ("AvgPool2dInfo", 6, "avg", ["cat"], struct.pack("<8HBB", 8, 8, 0, 0, 0, 0, 1, 1, 0, 0)),
    ("TensorReshapeInfo", 13, "flat", ["avg"], struct.pack("<Q2H", 2, 65535, 20)),
    ("FullConnectionInfo", 17, "fc", ["flat"], struct.pack("<HHB", 20, 2, 1) + halves(range(40)) + halves([7, 8])),
]
MACS = 36 * 64 + 36 * 16 + 40


def network(layers=LAYERS, outputs=("fc",), macs=MACS, size=(8, 8), counts=None):
    used = [name for layer in layers for name in layer[3]]
    out = s("VNModelInfo") + strings(outputs) + s("NetExtraInfo") + struct.pack("<IIIIIQ", 1000001, 7, 0, *size, macs)
    out += s("TimeInfo") + struct.pack("<6I", 2021, 6, 5, 4, 3, 2) + s("cpu") + s("a test")
    out += strings([layer[2] for layer in layers]) + struct.pack(f"<Q{len(layers)}H", len(layers), *(layer[1] for layer in layers))
    for kind, code, name, inputs, fields in layers:
        uses = used.count(name) if counts is None else counts
        out += s(kind) + struct.pack("<H", code) + s(name) + strings(inputs) + struct.pack("<H", uses) + fields
    return out


def conversions(items):
    return strings([index for index, _kernel in items]) + b"".join(s(kernel) + s("") for _index, kernel in items)


def target(name="", layers=()):
    out = s(name) + strings([layer[2] for layer in layers])
    for layer in layers:
        out += s("") + conversions([("0", "Transform")] if layer[3] else [])
        if layer[0] == "Conv2dInfo":
            out += s("Conv2d_K1x3") + s("InferenceParamConv2DQuant") + struct.pack("<HH", 10, 12)
        else:
            out += s("Other") + s("")
        out += conversions([])
    return out


def model(names=("first", "second"), networks=None, targets=None):
    body = network() + network(LAYERS[:3], ["leaky"], 36 * 64) if networks is None else networks
    if targets is None:
        targets = target("SSE2", LAYERS) + target() * 7 + target() * 3 + target("ARM-V8", LAYERS[:3]) + target() * 4
    head = b"/N\0\0" + s("General") + struct.pack("<II", 1, 1) + s("VNModelInfoArr") + strings(names)
    return head + body + strings(names) + targets
