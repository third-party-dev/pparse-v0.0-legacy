"""Synthetic Samsung .nnc files: NNC3 wrapper or bare ENNC, with an NCP v27, v28 or v29 (FORMAT-nnc.md).

``nnc3(version)`` and ``ennc(version)`` return the bytes. Data only; nothing is real NPU code.
"""

from __future__ import annotations

import struct
from typing import Any, Optional

from fixtures_flexbuffers import encode
from fixtures_tflite import FB, buffer_table, i32, i8, string, table, tables, u32, u64, u8, vec

from thirdparty.pparse.lazy.nnc import meta

ISA = bytes(range(1, 65))
WEIGHT = bytes(range(100, 148))
CDATA = bytes(range(200, 232))
INPUT_SHAPE = [1, 3, 2, 2]


def _pad(data: bytes, align: int) -> bytes:
    return data + bytes(-len(data) % align)


def ncp(version: int = 28, sections: bool = False, address_index: Optional[int] = None) -> bytes:
    """Header, group, address and memory vectors, then isa, weight and cdata in the body.

    ``sections``: weight and cdata live in wrapper sections, so their address offsets are 0.
    ``address_index``: override the weight record's address index.
    """
    layout = meta.NCP_LAYOUTS[version]
    vectors: dict[str, list[bytearray]] = {}

    def record(name: str, fields: dict[int, int]) -> None:
        out = bytearray(layout.vectors[name][2])
        for at, value in fields.items():
            struct.pack_into("<I", out, at, value)
        vectors.setdefault(name, []).append(out)

    sizes = {name: layout.vectors[name][2] for name in ("group", "address", "memory")}
    body = layout.header_size + sizes["group"] + 2 * sizes["address"] + 2 * sizes["memory"] + 64
    data = [ISA, bytes(32), b"" if sections else WEIGHT, bytes(16), b"" if sections else CDATA]
    weight_at = len(ISA) + 32
    cdata_at = weight_at + len(data[2]) + 16
    base = body if version == 27 else 0  # v27 data addresses count from the NCP start
    record("group", {layout.group[0]: 0, layout.group[1]: len(ISA)})
    for offset, size in ((weight_at, len(WEIGHT)), (cdata_at, len(CDATA))):
        record("address", {layout.address[0]: 0 if sections else base + offset, layout.address[1]: size})
    kinds = {name: kind for kind, name in layout.memory_data.items()}
    for i, name in enumerate(("weight", "cdata")):
        index = address_index if address_index is not None and name == "weight" else i
        record("memory", {0: kinds[name], layout.memory_address_index: index})

    header = bytearray(layout.header_size)
    payload = b"".join(data)
    struct.pack_into("<5I", header, 0, meta.NCP_MAGIC, version, 0x1000, 0x0C, 0x03010100)
    struct.pack_into("<I", header, layout.header_size - 4, meta.NCP_END_MAGIC)
    name_at = layout.model_name[0]
    header[name_at : name_at + 5] = b"tiny\0"
    for at, _ in layout.build_strings:
        header[at : at + 9] = b"CDI:test\0"
    struct.pack_into("<II", header, layout.body_field, body, len(payload))
    cursor = layout.header_size
    for name in ("group", "address", "memory"):
        offset_at, count_at, _ = layout.vectors[name]
        struct.pack_into("<I", header, offset_at, cursor)
        struct.pack_into("<I", header, count_at, len(vectors[name]))
        cursor += sum(len(r) for r in vectors[name])
    head = bytes(header) + b"".join(bytes(r) for name in ("group", "address", "memory") for r in vectors[name])
    return head + bytes(body - len(head)) + payload


def options_map(encrypted: bool = False) -> bytes:
    value = {"NPUC_VERSION": "v0.0.test", "SOC_TYPE": "Root", "COMPILED_COMMAND": "snc -m tiny", "NAME": "tiny"}
    if encrypted:
        value.update(Encripted="true", COMPILED_COMMAND="00ff17", NAME="abcd")
    return encode(value)


def _operator(opcode: int, inputs: list, outputs: list, kind: int, options: dict, hw: int) -> Any:
    fields: dict[int, Any] = {1: vec("i", inputs), 2: vec("i", outputs), 3: u8(kind), 4: table(options), 9: u8(hw)}
    if opcode:
        fields[0] = u32(opcode)
    return table(fields)


def _tensor(name: str, shape: list, dtype: int, buffer: int = 0, producer: Optional[int] = None,
            consumers: tuple = (), binding: int = 0) -> Any:
    fields: dict[int, Any] = {0: vec("i", shape), 3: string(name)}
    if dtype:
        fields[1] = i8(dtype)
    if buffer:
        fields[2] = u32(buffer)
    if producer is not None:
        fields[8] = u32(producer)
    if consumers:
        fields[9] = vec("i", list(consumers))
    if binding:
        fields[12] = u32(binding)
    return table(fields)


def model(version: int, ncp_length: int, ncp_buffer: Any, options_type: int = 127, encrypted: bool = False) -> bytes:
    """CAST -> ENN_NPU -> CAST, with the NCP as the ``NPU_BINARY`` constant."""
    tensors = [
        _tensor("input_0", INPUT_SHAPE, 0, consumers=(0,), binding=1 | 1 << 24),
        _tensor("input_half", INPUT_SHAPE, 1, producer=0, consumers=(1,), binding=2),
        _tensor("output_half", INPUT_SHAPE, 1, producer=1, consumers=(2,), binding=3),
        _tensor("output_0", INPUT_SHAPE, 0, producer=2, binding=4 | 2 << 24),
        _tensor("NPU_BINARY", [ncp_length], 3, buffer=1),
    ]
    npu = {0: vec("bytes", options_map(encrypted)), 1: string("tiny_npu")}
    operators = [
        _operator(0, [0], [1], 37, {1: i8(1)}, 1),
        _operator(1, [1, 4], [2], options_type, npu, 4),
        _operator(0, [2], [3], 37, {0: i8(1)}, 1),
    ]
    subgraph = table({
        0: tables(tensors), 1: vec("i", [0]), 2: vec("i", [3]), 3: tables(operators), 4: string("tiny_simplify"),
    })
    root = {
        0: u32(version),
        1: tables([table({0: i8(53), 3: i32(53)}), table({0: i8(127), 3: i32(1013)})]),
        2: tables([subgraph]),
        3: string("input_0: float32[1,3,2,2]"),
        4: tables([buffer_table(), ncp_buffer]),
        7: tables([table({2: string("Ev0.0.0@Lv0.0.0@Root")})]),
    }
    return FB().build(root, identifier=b"ENNC")


def ennc(ncp_version: int = 27, payload: Optional[bytes] = None, **options: Any) -> bytes:
    """Bare ENNC (container 212): the NCP is inline in ``Buffer.data``."""
    blob = ncp(ncp_version) if payload is None else payload
    return model(212, len(blob), buffer_table(blob), **options)


def nnc3(ncp_version: int = 28, payload: Optional[bytes] = None, **options: Any) -> bytes:
    """``NNC3`` wrapper: header, ENNC FlatBuffer at 0x1000, then 1 section (3 for NCP v29)."""
    three = ncp_version == 29
    blob = ncp(ncp_version, sections=three) if payload is None else payload
    parts = [blob] + ([WEIGHT, CDATA] if three else [])
    version = 307 if three else 303
    fb_size = 0x1000
    while True:
        ref = table({1: u64(fb_size), 2: u64(len(blob))})
        flatbuffer = model(version, len(blob), ref, **options)
        if len(flatbuffer) <= fb_size:
            break
        fb_size += 0x1000
    body = _pad(flatbuffer + bytes(fb_size - len(flatbuffer)), 0x1000)
    records = b""
    for index, part in enumerate(parts, 1):
        records += meta.SECTION.pack(index, 0, len(body), len(part))
        body += _pad(part, 0x1000)
    header = meta.WRAPPER.pack(b"NNC3", version, 0x1000, 0, fb_size, len(parts), 0) + records
    return _pad(header, 0x1000) + body
