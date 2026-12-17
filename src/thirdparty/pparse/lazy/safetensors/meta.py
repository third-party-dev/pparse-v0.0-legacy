"""Safetensors wire metadata and validation (see FORMAT-safetensors.md)."""

from __future__ import annotations

import json
from typing import Any

# The reference reader limits the JSON header to 100 decimal MB.
MAX_HEADER_SIZE = 100_000_000
MAX_INDEX_SIZE = 64 << 20
# Offsets are unsigned on the wire and have to fit the reader's file positions.
MAX_FILE_OFFSET = (1 << 63) - 1
MAX_U64 = (1 << 64) - 1
JSON_WHITESPACE = b" \t\n\r"

# Name: (bits per element, native NumPy dtype code if available).
DTYPES = {
    "BOOL": (8, "?"),
    "U8": (8, "u1"),
    "I8": (8, "i1"),
    "U16": (16, "u2"),
    "I16": (16, "i2"),
    "U32": (32, "u4"),
    "I32": (32, "i4"),
    "U64": (64, "u8"),
    "I64": (64, "i8"),
    "F16": (16, "f2"),
    "F32": (32, "f4"),
    "F64": (64, "f8"),
    "C64": (64, "c8"),
    "BF16": (16, None),
    "F8_E4M3": (8, None),
    "F8_E5M2": (8, None),
    "F8_E8M0": (8, None),
    "F8_E4M3FNUZ": (8, None),
    "F8_E5M2FNUZ": (8, None),
    "F4": (4, None),
    "F6_E2M3": (6, None),
    "F6_E3M2": (6, None),
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(text: str) -> None:
    raise ValueError(f"invalid JSON constant {text}")


def parse_object(raw: bytes) -> dict[str, Any]:
    # Browsing metadata must not depend on the permissive rules of the generic
    # progressive JSON parser. Decode before the object hook collapses keys.
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds the decoder's limit") from exc
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def header_metadata(header: dict[str, Any]) -> dict[str, str]:
    metadata = header.get("__metadata__")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
        raise ValueError("__metadata__ must map strings to strings")
    return metadata


def _unsigned(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_U64


def tensor_offsets(record: Any, limit: int) -> tuple[int, int]:
    offsets = record.get("data_offsets") if isinstance(record, dict) else None
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(_unsigned(offset) for offset in offsets):
        raise ValueError("data_offsets must contain two nonnegative file positions")
    begin, end = offsets
    if not begin <= end <= limit:
        raise ValueError("data_offsets are reversed or outside the supported file range")
    return begin, end


def tensor_layout(record: dict[str, Any]) -> tuple[str, list[int], int | None, int | None]:
    dtype, shape = record.get("dtype"), record.get("shape")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError("dtype must be a nonempty string")
    if not isinstance(shape, list) or not all(_unsigned(dim) for dim in shape):
        raise ValueError("shape must contain nonnegative integer dimensions")

    elements = 0 if 0 in shape else 1
    if elements:
        for dim in shape:
            elements *= dim
            if elements > MAX_U64:
                raise ValueError("shape product exceeds the supported element count")
    bits, _ = DTYPES.get(dtype, (None, None))
    if bits is None:
        return dtype, shape, elements, None

    length, remainder = divmod(elements * bits, 8)
    if remainder:
        raise ValueError("tensor data must occupy a whole number of bytes")
    return dtype, shape, elements, length


def valid_shard_name(name: Any) -> bool:
    return (
        isinstance(name, str)
        and len(name) > len(".safetensors")
        and name.lower().endswith(".safetensors")
        and not any(char in name for char in "/\\:\x00")
    )


def index_weight_map(index: dict[str, Any]) -> dict[str, str]:
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or not all(valid_shard_name(name) for name in mapping.values()):
        raise ValueError("weight_map must be a nonempty object of Safetensors sibling filenames")
    return mapping
