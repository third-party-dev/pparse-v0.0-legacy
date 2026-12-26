"""Generated Circle models (stdlib only); slot numbers are the schema's (data/fbs/circle/schema.fbs)."""

import struct

from fixtures_tflite import (
    FB, boolean, buffer_table, i8, i32, i64, opcode_table, operator_table, string, subgraph_table, table, tables, tensor_table, u8, u32, u64, vec,
)

UINT4, GGML_Q4_0, MXFP4, MXINT8 = -1, -2, -6, -7
EXTERNAL = (struct.pack("<f", 1.0), struct.pack("<3f", 2.0, 3.0, 4.0))
OPTIONS_BLOB = b"\x01\x02\x03\x04\x05"
WEIGHTS = struct.pack("<2f", 0.5, -0.5)


def _opcode(deprecated, extended=None, custom=""):
    fields = {0: i8(deprecated)}
    if extended is not None:
        fields[3] = i32(extended)
    if custom:
        fields[1] = string(custom)
    return table(fields)


def _tensor(name, shape, type_id=0, buffer=0, compression=0):
    ref = tensor_table(name, shape, type_id, buffer)
    if compression:
        ref.value[10] = i8(compression)
    return ref


def training():
    """A CTR0 buffer: version 1, SGD 0.001, 2 epochs, batch size 64."""
    return FB().build(
        {0: u32(1), 2: u8(1), 3: table({0: _f32(0.001)}), 5: u8(1), 6: table({0: boolean(True)}), 7: i32(2), 8: i32(64)}, b"CTR0"
    )


def _f32(value):
    scalar = u32(0)
    scalar.fmt, scalar.value = "f", value
    return scalar


def classic(with_training=True):
    """FULLY_CONNECTED with an omitted bias, inline weights, a training buffer and an unreferenced one."""
    buffers = [buffer_table(), buffer_table(), buffer_table(WEIGHTS), buffer_table(b"\x07" * 9)]
    root = {
        1: tables([_opcode(9)]),
        2: tables([subgraph_table(
            "main",
            [_tensor("in", [1, 2], buffer=1), _tensor("w", [1, 2], buffer=2), _tensor("out", [1, 1], buffer=1)],
            [0], [2], [operator_table(0, [0, 1, -1], [2], (8, {0: i8(0)}))])]),
        3: string("ONE-tflite2circle"),
    }
    if with_training:
        buffers.append(buffer_table(training()))
        root[6] = tables([table({0: string("CIRCLE_TRAINING"), 1: u32(4)})])
    root[4] = tables(buffers)
    return FB().build(root, b"CIR0")


def modern():
    """Negative types and opcodes, sparse union tags, external buffers and external custom options."""

    def build(ext):
        tensors = [
            _tensor("x", [3], UINT4, 1), _tensor("ggml", [32], GGML_Q4_0, 2), _tensor("huff", [2, 2], 0, 3, compression=1),
            _tensor("mx", [4], MXFP4), _tensor("a", [1], 0, 4), _tensor("b", [3], 0, 5),
        ]
        custom = operator_table(3, [0], [3])
        custom.value.update({9: u64(ext[2]), 10: u64(len(OPTIONS_BLOB))})
        ops = [
            operator_table(0, [0], [3], (254, {0: _f32(1e-5)})),
            operator_table(1, [0], [3], (248, {0: string("sub.circle")})),
            operator_table(2, [4, 5], [3], options2=(1, {0: i64(1)})),
            custom,
        ]
        buffers = [
            buffer_table(), buffer_table(b"\x21\x03"), buffer_table(bytes(range(1, 19))), buffer_table(b"\xab\xcd"),
            buffer_table(offset=ext[0], size=4), buffer_table(offset=ext[1], size=12),
        ]
        return FB().build(
            {
                0: u32(0), 1: tables([_opcode(-2), _opcode(-8), _opcode(127, 169), _opcode(32, 32, "Mine")]),
                2: tables([subgraph_table("m", tensors, [0], [3], ops)]), 4: tables(buffers),
            }, b"CIR0")

    size = len(build((16, 16, 16)))
    first = -(-size // 16) * 16
    ext = (first, first + 16, first + 32)
    out = build(ext).ljust(first, b"\0")
    return out + EXTERNAL[0].ljust(16, b"\0") + EXTERNAL[1].ljust(16, b"\0") + OPTIONS_BLOB


if __name__ == "__main__":
    import os

    for name, data in (("classic.circle", classic()), ("modern.circle", modern())):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", name), "wb") as f:
            f.write(data)
        print(name, len(data))
