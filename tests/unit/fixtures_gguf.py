"""GGUF fixture writer (stdlib only, independent of ``lazy/gguf/meta.py``).

``gguf_bytes`` writes header, KVs, tensor infos, zero padding and tiled tensor data. Every hostile case is a
keyword override or a raw replacement, so tests do not hand-assemble bytes.

A KV value is ``(value_type, python value)``; an array is ``(9, (elem_type, [values...]))`` and a nested array
element is again ``(9, (elem_type, [...]))``.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)

# bytes per tensor element for the plain types the fixtures use: ggml_type -> (elements, bytes) per block
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 24: (1, 1), 26: (1, 4)}


def u(version: int, endian: str) -> str:
    return endian + ("I" if version == 1 else "Q")


def encode_value(vtype: int, value: Any, version: int = 3, endian: str = "<") -> bytes:
    if vtype in SCALARS:
        return struct.pack(endian + SCALARS[vtype], value)
    if vtype == STRING:
        raw = value if isinstance(value, bytes) else value.encode()
        return struct.pack(u(version, endian), len(raw)) + raw
    if vtype == ARRAY:
        elem_type, items = value
        body = b"".join(encode_value(elem_type, item, version, endian) for item in items)
        return struct.pack(endian + "I", elem_type) + struct.pack(u(version, endian), len(items)) + body
    raise ValueError(vtype)


def encode_kv(key: str, vtype: int, value: Any, version: int = 3, endian: str = "<") -> bytes:
    raw = key.encode()
    return (
        struct.pack(u(version, endian), len(raw)) + raw + struct.pack(endian + "I", vtype)
        + encode_value(vtype, value, version, endian)
    )  # fmt: skip


def tensor(name: str, dims: Sequence[int], ggml_type: int = 0, nbytes: Optional[int] = None, **extra: Any) -> Dict[str, Any]:
    """A tensor spec; ``nbytes`` defaults to the dense size for the types in ``BLOCKS``."""
    if nbytes is None:
        elems, size = BLOCKS[ggml_type]
        count = 1
        for d in dims:
            count *= d
        nbytes = count // elems * size
    return dict(name=name, dims=list(dims), type=ggml_type, nbytes=nbytes, **extra)


def pad(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def gguf_bytes(
    kvs: Sequence[Tuple[str, int, Any]] = (("general.architecture", STRING, "llama"),),
    tensors: Sequence[Dict[str, Any]] = (),
    version: int = 3,
    endian: str = "<",
    alignment: int = 32,
    pad_after_infos: bool = True,
    tensor_count: Optional[int] = None,
    kv_count: Optional[int] = None,
    trailing: bytes = b"",
    fill: int = 0,
    data_fill: Optional[int] = None,
) -> bytes:
    """Build a GGUF file. ``tensor`` specs may carry ``offset`` (override of the tiled offset) and ``data``."""
    width = u(version, endian)
    infos = b""
    running = 0
    blobs: List[bytes] = []
    for spec in tensors:
        name = spec["name"].encode()
        offset = spec.get("offset", running)
        infos += struct.pack(width, len(name)) + name + struct.pack(endian + "I", len(spec["dims"]))
        infos += b"".join(struct.pack(width, d) for d in spec["dims"])
        infos += struct.pack(endian + "IQ", spec["type"], offset)
        body = spec.get("data", bytes([data_fill if data_fill is not None else len(blobs) + 1]) * spec["nbytes"])
        blobs.append(body + bytes(pad(len(body), alignment) - len(body)))
        running += pad(spec["nbytes"], alignment)
    count_t = len(tensors) if tensor_count is None else tensor_count
    count_k = len(kvs) if kv_count is None else kv_count
    head = b"GGUF" + struct.pack(endian + "I", version) + struct.pack(width, count_t) + struct.pack(width, count_k)
    body = head + b"".join(encode_kv(k, t, v, version, endian) for k, t, v in kvs) + infos
    if tensors or pad_after_infos:
        body += bytes([fill]) * (pad(len(body), alignment) - len(body))
    return body + b"".join(blobs) + trailing
