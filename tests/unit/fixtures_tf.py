"""Hand-written TensorFlow messages: a memory-mapped GraphDef as memmapped_file_system_writer.cc lays it out."""

import struct


def varint(value):
    out = b""
    while value > 0x7F:
        out, value = out + bytes([value & 0x7F | 0x80]), value >> 7
    return out + bytes([value])


def field(number, value):
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def shape(*dims):
    return b"".join(field(2, field(1, dim)) for dim in dims)


def node(name, op, inputs=(), **attrs):
    body = field(1, name) + field(2, op) + b"".join(field(3, item) for item in inputs)
    return field(1, body + b"".join(field(5, field(1, key) + field(2, value)) for key, value in attrs.items()))


def memmapped(lengths=True, floats=(1.5, -2.0, 0.25, 8.0)):
    data = struct.pack(f"<{len(floats)}f", *floats)
    region = "memmapped_package://weights"
    graph = node("x", "Placeholder", dtype=field(6, 1))
    graph += node("weights", "ImmutableConst", dtype=field(6, 1), shape=field(7, shape(2, 2)), memory_region_name=field(2, region))
    graph += node("y", "MatMul", ["x", "weights"], T=field(6, 1))
    start = len(data) + 48  # the writer aligns tensors, not the graph; any gap has to be accounted for
    size = [len(data), len(graph)] if lengths else [0, 0]
    directory = b""
    for name, offset, length in ((region, 0, size[0]), ("memmapped_package://.", start, size[1])):
        element = (field(1, offset) if offset else b"") + field(2, name) + (field(3, length) if length else b"")
        directory += field(1, element)
    body = data + bytes(48) + graph
    return body + directory + struct.pack("<Q", len(body))
