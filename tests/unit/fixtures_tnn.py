"""Write small TNN models that hold every resource layout. TNN's own loader and packer reproduce them (tests/labs/tnn)."""

import struct

V1, V2 = 0xFABC0002, 0xFABC0004
WIDTH = {0: 4, 1: 2, 2: 1, 3: 4, 4: 2, 5: 8, 6: 4}


def text(value):
    return struct.pack("<i", len(value)) + value.encode()


def raw(kind, dims, version=2, fill=None):
    """A buffer record of ``dims`` elements; ``dims=None`` is the empty buffer."""
    if dims is None:
        return struct.pack("<Iii", V2 if version == 2 else V1, 0, 0)
    count = 1
    for dim in dims:
        count *= dim
    data = fill if fill is not None else bytes(i * 7 % 251 for i in range(count * WIDTH[kind]))
    head = struct.pack("<Iii", V2 if version == 2 else V1, kind, len(data))
    return head + (struct.pack(f"<i{len(dims)}i", len(dims), *dims) if version == 2 else b"") + data


def resource(number, kind, name, body):
    return struct.pack("<i", number) + text(kind) + text(name) + body


def layers(version=2):
    """(type, layer_type.h number, parameters, resource body or None) for each layer; every one has one input."""
    def buf(kind, *dims):
        return raw(kind, list(dims), version)

    def named(name, *numbers):
        return text(name) + b"".join(struct.pack("<i", n) for n in numbers)

    empty = raw(0, None, version)
    conv = "1 3 4 3 3 1 1 1 1 1 -1 1 1 0 "
    return [
        ("Convolution", 1, conv, named("l0", 1) + buf(0, 4, 3, 3, 3) + buf(0, 4)),
        ("Convolution", 1, conv.replace("1 -1 1 1 0", "0 -1 1 1 0"), named("l1", 0) + buf(1, 4, 3, 3, 3)),
        ("DynamicRangeQuantizedConvolution", 1, conv, named("l2", 1) + buf(2, 4, 3, 3, 3) + buf(0, 4) + buf(2, 4) + buf(0, 4)),
        ("InnerProduct", 19, "5 1 0 1 ", named("l3") + buf(0, 5, 4) + buf(0, 5)),
        ("DynamicRangeQuantizedInnerProduct", 19, "5 1 0 1 ", named("l4") + buf(2, 5, 4) + buf(0, 5) + buf(2, 1) + buf(0, 1)),
        ("BatchNormCxx", 2, "", buf(0, 4) + empty),
        ("InstBatchNormCxx", 43, "4 1e-05 ", buf(0, 4) + buf(0, 4)),
        ("PReLU", 35, "0 1 ", named("l7") + buf(0, 4)),
        ("Add", 38, "1 ", buf(0, 1, 4, 1, 1)),
        ("Const", 100, "2 2 3 ", buf(5, 2, 3)),
        ("Gather", 104, "0 1 1 ", struct.pack("<i", 1) + buf(0, 6, 2) + struct.pack("<i", 1) + buf(3, 3)),
        ("Gather", 104, "0 0 1 ", struct.pack("<i", 0) + struct.pack("<i", 1) + buf(3, 3)),
        ("MatMul", 105, "1 ", buf(0, 4, 4)),
        ("ScatterND", 305, "", b"\x01" + buf(3, 2, 1) + b"\x00"),
        ("Concat", 8, "1 ", None),
        ("Permute", 32, "4 0 2 3 1 ", None),
    ]


def model(version=2, chosen=None, constants=True):
    """``(proto, model)`` bytes: a chain of the layers above, and a map of two constants."""
    chosen = layers(version) if chosen is None else chosen
    magic = V2 if version == 2 else V1
    blobs = sorted(["data"] + [f"b{i}" for i in range(len(chosen))])
    lines = [f"1 {len(blobs)} 1 {magic} ", "data 4 1 3 8 8 0 " if version == 2 else "data 1 3 8 8 ", " " + " ".join(blobs) + " ",
             f"b{len(chosen) - 1} ", f" {len(chosen)} "]
    body, count = b"", 0
    for index, (kind, number, params, content) in enumerate(chosen):
        lines.append(f"{kind} l{index} 1 1 {f'b{index - 1}' if index else 'data'} b{index} {params}")
        if content is not None:
            body, count = body + resource(number, kind, f"l{index}", content), count + 1
    tail = b""
    if constants:
        tail = struct.pack("<Ii", magic, 2) + text("c0") + raw(3, [2], version) + text("c1") + raw(0, [2, 2], version)
    return "".join(f'"{line},"\n' for line in lines).encode(), struct.pack("<Ii", magic, count) + body + tail
