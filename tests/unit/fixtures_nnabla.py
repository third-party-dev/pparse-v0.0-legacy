"""Small representative NNabla inputs without the producer runtimes."""

import io
import struct
import zipfile

TEXT = b"""network {
  name: "model"
  batch_size: 1
  variable { name: "x" type: "Buffer" shape { dim: -1 dim: 2 } }
  variable { name: "w" type: "Parameter" shape { dim: 2 } }
  variable { name: "y" type: "Buffer" shape { dim: 2 } }
  function { name: "sum" type: "Add2" input: "x" input: "w" output: "y" add2_param { inplace: false } }
}
executor { name: "default" network_name: "model" data_variable { variable_name: "x" }
           output_variable { variable_name: "y" } }
"""


def varint(value):
    out = bytearray()
    while value > 127:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def field(number, payload):
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def weights(packed=True):
    array = struct.pack("<ff", 2.5, -1.0)
    data = field(100, array) if packed else varint(805) + array[:4] + varint(805) + array[4:]
    return field(200, field(1, b"w") + field(20, field(1, b"\x02")) + data)


def archive(member=None, *, compression=zipfile.ZIP_STORED):
    if member is None:
        member = {"parameter.protobuf": weights()}
    output = io.BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=compression) as pack:
        for name, raw in {"nnp_version.txt": b"0.1\n", "network.nntxt": TEXT, **member}.items():
            pack.writestr(name, raw)
    return output.getvalue()


def nnb_bytes(version=2, order="<", dtype=0):
    offsets = []
    data = bytearray()

    def alloc(fmt, *values):
        offsets.append(len(data))
        data.extend(struct.pack(order + fmt, *values))
        data.extend(b"\0" * (-len(data) % 4))
        return len(offsets) - 1

    inputs = alloc("I", 0)
    outputs = alloc("I", 2)
    buffers = alloc("II", 8 if version == 2 else 32, 8 if version == 2 else 32)
    dims = alloc("I", 8)
    x = alloc("IiIB3xi", 0, 1, dims, 0, -1)
    if dtype == 3:
        raw = alloc("B", 0b10110101)
    elif dtype == 2:
        raw = alloc("8b", *range(8))
    elif dtype == 1:
        raw = alloc("8h", *range(8))
    else:
        raw = alloc("8f", *range(8))
    w = alloc("IiIB3xi", 1, 1, dims, (0x20 if dtype in (1, 2) else 0) | dtype, raw)
    y = alloc("IiIB3xi", 2, 1, dims, 0, -2)
    variables = alloc("III", x, w, y)
    function = alloc("HHiIiI", 71, 0, 1, inputs, 1, outputs)
    functions = alloc("I", function)
    prefix = struct.pack(
        order + "14I",
        version,
        44,
        2,
        buffers,
        3,
        variables,
        1,
        functions,
        1,
        inputs,
        1,
        outputs,
        len(offsets),
        len(data),
    )
    return prefix + struct.pack(order + f"{len(offsets)}I", *offsets) + data


def _native_layout(code):
    """Offsets of each pack letter under native alignment (what ``struct.pack(code)`` does on the exporter's host)."""
    at, offsets = 0, []
    for letter in code:
        size = struct.calcsize(letter)
        at += -at % size
        offsets.append(at)
        at += size
    return offsets, at


def nnb_with_functions(functions, order="<", api_level=45):
    """An NNB v3 file written the way ``nnablart/nnb.py`` writes one (allocation order and argument packing).

    ``functions``: ``(op_id, code, values)``; each list value in ``values`` gets its own allocation before the function
    record and becomes ``count, index`` in the packed arguments. Every function reads variable 0 and writes variable 1.
    """
    offsets = []
    data = bytearray()

    def alloc(raw):
        offsets.append(len(data))
        data.extend(raw)
        data.extend(b"\0" * (-len(data) % 4))
        return len(offsets) - 1

    buffers = alloc(struct.pack(order + "I", 32))
    dims = alloc(struct.pack(order + "I", 8))
    x = alloc(struct.pack(order + "IiIB3xi", 0, 1, dims, 0, -1))
    y = alloc(struct.pack(order + "IiIB3xi", 1, 1, dims, 0, -1))
    variables = alloc(struct.pack(order + "II", x, y))
    graph_in = alloc(struct.pack(order + "I", 0))
    graph_out = alloc(struct.pack(order + "I", 1))
    records = []
    for op, code, values in functions:
        head = struct.pack(order + "H", op) + struct.pack(order + "H", 0)
        head += struct.pack(order + "iI", 1, alloc(struct.pack(order + "I", 0)))
        head += struct.pack(order + "iI", 1, alloc(struct.pack(order + "I", 1)))
        packed = []
        for value in values:
            if isinstance(value, list):
                packed += [len(value), alloc(struct.pack(order + f"{len(value)}i", *value))]
            else:
                packed.append(value)
        if order == "<" and struct.pack("@i", 1) == struct.pack("<i", 1):
            tail = struct.pack(code, *packed)  # exactly the exporter's call on a little-endian host
        else:
            layout, size = _native_layout(code)
            tail = bytearray(size)
            for letter, at, value in zip(code, layout, packed):
                struct.pack_into(order + letter, tail, at, value)
            tail = bytes(tail)
        records.append(alloc(head + tail))
    function_list = alloc(struct.pack(order + f"{len(records)}I", *records))
    prefix = struct.pack(order + "14I", 3, api_level, 1, buffers, 2, variables, len(records), function_list,
                         1, graph_in, 1, graph_out, len(offsets), len(data))  # fmt: skip
    return prefix + struct.pack(order + f"{len(offsets)}I", *offsets) + data
