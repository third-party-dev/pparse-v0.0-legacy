"""A writer following Barracuda 3.0.1 ``ModelWriter.Save``."""

import struct


def _s(text):
    encoded = text.encode("utf-8")
    return struct.pack("<i", len(text.encode("utf-16-le")) // 2) + encoded


def _a(values):
    return struct.pack(f"<i{len(values)}i", len(values), *values)


def _list(items, encode):
    return struct.pack("<i", len(items)) + b"".join(encode(item) for item in items)


def model(version=20, half=False, metadata=(("author", "né 🙂"),)):
    width, code = (2, "e") if half else (4, "f")
    layers = [
        ("const", 255, 0, [], [("w", [1, 1, 2, 3], 0, 6)]),
        ("dense", 1, 0, ["x", "w"], [("dense.bias", [1, 1, 1, 3], 6, 3)]),
        ("act", 50, 1, ["dense"], []),
    ]
    out = bytearray(struct.pack("<q", version))
    out += _list([("x", [-1, 1, 1, 2])], lambda i: _s(i[0]) + _a(i[1]))
    out += _list(["act"], _s)
    out += _list([], None)
    out += struct.pack("<i", len(layers))
    for name, kind, activation, inputs, tensors in layers:
        out += _s(name) + struct.pack("<ii", kind, activation) + _a([]) * 2 + _a([0, 0]) * 3
        out += struct.pack("<iff", -1, 1.0, 0.0) + _a([]) + _list(inputs, _s) + struct.pack("<i", len(tensors))
        for tensor, shape, offset, length in tensors:
            out += _s(tensor) + _a(shape) + struct.pack("<qii", offset, width, length)
    if version >= 20:
        out += struct.pack("<i", 1 if half else 0)
    if version >= 19:
        out += bytes(16 - len(out) % 16)
    out += struct.pack(f"<9{code}", *range(9))
    if version >= 18:
        out += _s("ONNX") + _s("9") + _s("unit-test") + _list([("act", "note")], lambda w: _s(w[0]) + _s(w[1]))
        out += _list(list(metadata), lambda kv: _s(kv[0]) + _s(kv[1]))
    return bytes(out)
