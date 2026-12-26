"""Generate the GGUF fixtures (standard library only, deterministic). ``gguf`` is also used by the tests."""

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
CODES = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "B", U64: "Q", I64: "q", F64: "d"}
# ggml type -> (elements, bytes) of a block, for the types used here.
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 26: (1, 4)}


def gguf(metadata, tensors, version=3, order="<", alignment=32):
    """``metadata``: (key, type, value), an array's value being (element type, items). ``tensors``: (name, dims, ggml
    type) or (name, dims, ggml type, offset)."""
    size = lambda n: struct.pack(order + ("I" if version == 1 else "Q"), n)  # noqa: E731
    string = lambda s: size(len(s)) + s  # noqa: E731
    u32 = lambda n: struct.pack(order + "I", n)  # noqa: E731

    def value(t, v):
        if t == STRING:
            return string(v if isinstance(v, bytes) else v.encode())
        if t == ARRAY:
            elem, items = v
            return u32(elem) + size(len(items)) + b"".join(value(elem, i) for i in items)
        return struct.pack(order + CODES[t], v)

    out = b"GGUF" + u32(version) + size(len(tensors)) + size(len(metadata))
    for key, t, v in metadata:
        out += string(key.encode()) + u32(t) + value(t, v)
    data = b""
    for i, (name, dims, t, *offset) in enumerate(tensors):
        elements, count = BLOCKS.get(t, (1, 1))[0], 1
        for d in dims:
            count *= d
        out += string(name.encode()) + u32(len(dims)) + b"".join(size(d) for d in dims) + u32(t)
        out += struct.pack(order + "Q", offset[0] if offset else len(data))
        data += bytes([(i + 1) % 256]) * (count // elements * BLOCKS.get(t, (1, 1))[1])
        data += bytes(-len(data) % alignment)
    return out + (bytes(-len(out) % alignment) + data if tensors else b"")


METADATA = [
    ("general.architecture", STRING, "llama"), ("general.alignment", U32, 64),
    ("t.u8", U8, 255), ("t.i8", I8, -1), ("t.u16", U16, 65535), ("t.i16", I16, -2), ("t.i32", I32, -3), ("t.f32", F32, 1.5),
    ("t.bool", BOOL, 1), ("t.u64", U64, 2**64 - 1), ("t.i64", I64, -(2**63)), ("t.f64", F64, 0.1),
    ("tokenizer.ggml.tokens", ARRAY, (STRING, ["<s>", "", "caf\u00e9", b"\xff"])),
    ("tokenizer.ggml.scores", ARRAY, (F32, [0.0, -1.5])),
    ("t.many", ARRAY, (U8, list(range(256)) + [7])),
    ("t.nested", ARRAY, (ARRAY, [(I32, [1, 2]), (ARRAY, [(STRING, ["x"])]), (I32, [])])),
    ("t.none", ARRAY, (STRING, [])),
]
SPLIT = lambda no, count, tensors: [("split.no", U16, no), ("split.count", U16, count), ("split.tensors.count", I32, tensors)]  # noqa: E731
TENSORS = [("token_embd.weight", [32, 2], 2), ("blk.0.attn_q.weight", [3, 2], 0), ("output", [5], 1)]

if __name__ == "__main__":
    (ROOT / "plain.gguf").write_bytes(gguf(METADATA, TENSORS, alignment=64))
    (ROOT / "big-endian.gguf").write_bytes(gguf(METADATA[:12], [("t", [4], 26)], order=">", alignment=64))
    for i, own in enumerate(([], [("a", [4], 0), ("b", [2, 2], 26)], [("c", [3], 1)])):
        head = METADATA[:1] if i == 0 else []
        (ROOT / ("split-%05d-of-00003.gguf" % (i + 1))).write_bytes(gguf(head + SPLIT(i, 3, 3), own))
    (ROOT / "v1.gguf").write_bytes(gguf([("a", STRING, "b"), ("l", ARRAY, (STRING, ["x", "yz"]))], [("t", [2, 3], 0)], version=1))
