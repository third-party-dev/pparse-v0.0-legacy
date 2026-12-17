"""Synthetic Paddle files for the unit tests: DenseTensor records and streams (FORMAT-paddle.md, P2)."""

from __future__ import annotations

import struct
from typing import Iterable, Sequence


def varint(n: int) -> bytes:
    out = b""
    while True:
        byte, n = n & 0x7F, n >> 7
        out += bytes([byte | (0x80 if n else 0)])
        if not n:
            return out


def tensor_desc(code: int, dims: Sequence[int]) -> bytes:
    """``TensorDesc``: ``data_type`` (1) and unpacked ``dims`` (2); negative dims are 10-byte varints."""
    return b"\x08" + varint(code) + b"".join(b"\x10" + varint(d & ((1 << 64) - 1)) for d in dims)


def record(code: int, dims: Sequence[int], data: bytes = b"", lod: Iterable[Sequence[int]] = (), *, version: int = 0,
           tensor_version: int = 0, desc_size: int = -1) -> bytes:  # fmt: skip
    """One record. ``desc_size=-1`` writes the real size; any other value is written as is (hostile tests)."""
    levels = list(lod)
    out = struct.pack("<IQ", version, len(levels))
    for level in levels:
        out += struct.pack("<Q", 8 * len(level)) + b"".join(struct.pack("<Q", x) for x in level)
    desc = tensor_desc(code, dims)
    return out + struct.pack("<Ii", tensor_version, len(desc) if desc_size == -1 else desc_size) + desc + data


def f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def stream(*records: bytes) -> bytes:
    return b"".join(records)


FP32, INT64, BOOL, FP16, BF16, COMPLEX64 = 5, 3, 0, 4, 22, 23


def three_records() -> bytes:
    """Three records: FP32 [2], INT64 [2, 2] and a BOOL [3], the last with a LoD level."""
    return stream(
        record(FP32, [2], f32(1.0, 2.0)),
        record(INT64, [2, 2], struct.pack("<4q", 1, -2, 3, 4)),
        record(BOOL, [3], b"\x01\x00\x01", lod=[[0, 1, 3]]),
    )


# ----- ProgramDesc (protobuf) writer -----

DENSE_TENSOR, FEED_MINIBATCH, FETCH_LIST, RAW = 7, 9, 10, 17


def _field(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def _int(number: int, value: int) -> bytes:
    return varint(number << 3) + varint(value & ((1 << 64) - 1))


def var_desc(name: str, kind: int = DENSE_TENSOR, persistable: bool = False, dtype: int = FP32, dims: Sequence[int] = ()) -> bytes:
    vtype = _int(1, kind)
    if kind == DENSE_TENSOR:
        vtype += _field(3, _field(1, tensor_desc(dtype, dims)))
    return _field(1, name.encode()) + _field(2, vtype) + (_int(3, 1) if persistable else b"")


def program_bytes(variables: Iterable[bytes], version: int = 3002000, extra_ops: bytes = b"") -> bytes:
    block = _int(1, 0) + _int(2, -1) + b"".join(_field(3, v) for v in variables) + extra_ops
    return _field(1, block) + _field(4, _int(1, version))


def tiny_program(order: Sequence[str] = ("fc_0.w_0", "fc_0.b_0", "fc_1.w_0", "fc_1.b_0")) -> bytes:
    """Four persistable parameters (declared in ``order``) plus feed/fetch and a plain variable."""
    shapes = {"fc_0.w_0": [4, 3], "fc_0.b_0": [3], "fc_1.w_0": [3, 2], "fc_1.b_0": [2]}
    variables = [var_desc("feed", FEED_MINIBATCH, True), var_desc("fetch", FETCH_LIST, True), var_desc("x", dims=[-1, 4], dtype=FP32)]
    variables += [var_desc(n, persistable=True, dims=shapes[n]) for n in order]
    return program_bytes(variables)


def tiny_params(swap: bool = False) -> bytes:
    """Records in sorted-name order: fc_0.b_0 [3], fc_0.w_0 [4,3], fc_1.b_0 [2], fc_1.w_0 [3,2]."""
    records = [
        record(FP32, [3], f32(*range(3))),
        record(FP32, [4, 3], f32(*range(12))),
        record(FP32, [2], f32(*range(2))),
        record(FP32, [3, 2], f32(*range(6))),
    ]
    if swap:
        records[0], records[1] = records[1], records[0]
    return stream(*records)
