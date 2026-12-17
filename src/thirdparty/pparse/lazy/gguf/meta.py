#!/usr/bin/env python3

# gguf/meta.py

"""
Constants and tables for GGUF. Evidence: docs/formats/FORMAT-gguf.md (every claim below names its section).

Reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md and ggml ``src/gguf.cpp``.
The ggml_type table stays here until the shared dtype registry (``bd recall pparse-dtypes``) is accepted.
"""

from __future__ import annotations

import struct
from typing import Dict, Optional, Tuple

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32  # gguf.h GGUF_DEFAULT_ALIGNMENT

# Width of counts, string lengths, array counts and dims by version (FORMAT "Versions", E3 for 2-3,
# source-only for 1: llama.cpp b1100 ggml.c). The tensor ``offset`` is u64 in every version.
VERSION_WIDTHS: Dict[int, int] = {1: 4, 2: 8, 3: 8}
BIG_ENDIAN_VERSIONS = (2, 3)  # v1 had no big-endian files (FORMAT "Identification")

# Hostile-input limits (FORMAT "Structures"; ggml gguf.cpp l.20-21, l.330-343).
MAX_STRING = 1 << 30  # GGUF_MAX_STRING_LENGTH
MAX_ARRAY = 1 << 30  # GGUF_MAX_ARRAY_ELEMENTS
MAX_KEY = 65535  # gguf.md: key length limit; also the bound we read for tensor names
MAX_NAME = 64  # GGML_MAX_NAME: tensor names must be shorter (flagged, not fatal)
MAX_DIMS = 4  # GGML_MAX_DIMS
MAX_COUNT = 1 << 32  # tensor_count / metadata_count above this cannot be a real file (records are read one per step)
INLINE_ARRAY_BYTES = 64 << 10  # scalar arrays up to this size are read inline into the KV value
STRING_BATCH = 512  # strings of one array read per state step (each string is whole or not read)

# Minimum record sizes (bytes) used for the "count x record <= bytes left" check, by version width.
MIN_KV = {4: 4 + 4 + 1, 8: 8 + 4 + 1}  # key length + value type + one byte
MIN_TENSOR_INFO = {4: 4 + 4 + 4 + 8, 8: 8 + 4 + 4 + 8}  # name length + n_dims + type + offset

# metadata value types (gguf_metadata_value_type) -> (struct code, size)
VT_UINT8, VT_INT8, VT_UINT16, VT_INT16, VT_UINT32, VT_INT32, VT_FLOAT32, VT_BOOL = range(8)
VT_STRING, VT_ARRAY, VT_UINT64, VT_INT64, VT_FLOAT64 = 8, 9, 10, 11, 12

VALUE_TYPE_NAMES: Dict[int, str] = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool",
    8: "string", 9: "array", 10: "u64", 11: "i64", 12: "f64",
}  # fmt: skip
SCALAR_CODES: Dict[int, Tuple[str, int]] = {
    VT_UINT8: ("B", 1), VT_INT8: ("b", 1), VT_UINT16: ("H", 2), VT_INT16: ("h", 2),
    VT_UINT32: ("I", 4), VT_INT32: ("i", 4), VT_FLOAT32: ("f", 4), VT_BOOL: ("?", 1),
    VT_UINT64: ("Q", 8), VT_INT64: ("q", 8), VT_FLOAT64: ("d", 8),
}  # fmt: skip
INTEGER_TYPES = (VT_UINT8, VT_INT8, VT_UINT16, VT_INT16, VT_UINT32, VT_INT32, VT_UINT64, VT_INT64)

# (name, elements per block, bytes per block). Sizes from ggml-common.h static_asserts
# (FORMAT "Tensors", E5 against GGUFReader except Q8_1, E4 by tiling on real F32/Q4_0/Q8_0 files).
# Ids 4, 5, 31-33, 36-38 were removed upstream and ids >= 44 are not defined: they stay unknown.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),  # ggml: 36; gguf-py's GGML_QUANT_SIZES says 40 (stale)
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}  # fmt: skip

# Unquantized types: numpy dtype strings (byte order added by the view).
PLAIN_NUMPY: Dict[str, str] = {
    "F32": "f4", "F16": "f2", "F64": "f8", "I8": "i1", "I16": "i2", "I32": "i4", "I64": "i8",
}  # fmt: skip
PLAIN_NAMES = frozenset(PLAIN_NUMPY) | {"BF16", "F8_E4M3"}


class GgmlType:
    """The ggml_type table in the shapes the view and older callers use."""

    NAMES: Dict[int, str] = {k: v[0] for k, v in GGML_TYPES.items()}
    BLOCK_SIZE: Dict[int, Tuple[int, int]] = {k: (v[1], v[2]) for k, v in GGML_TYPES.items()}
    STTYPES: Dict[int, str] = {k: v[0] for k, v in GGML_TYPES.items() if v[0] in PLAIN_NAMES}

    @staticmethod
    def name(ggml_type: int) -> str:
        entry = GGML_TYPES.get(ggml_type)
        return entry[0] if entry else f"UNKNOWN({ggml_type})"


def tensor_nbytes(ggml_type: int, dims: Tuple[int, ...]) -> Tuple[int, Optional[Tuple[int, int]], Optional[int], Optional[str]]:
    """``(n_elements, block, nbytes, error)`` for a tensor; ``nbytes`` is ``None`` when it cannot be computed.

    ggml requires ``dims[0] % block_elems == 0`` (gguf.cpp:738). Python ints do not overflow, so
    sizes past the extraction are flagged by the caller, not here.
    """
    n = 1
    for d in dims:
        n *= d
    entry = GGML_TYPES.get(ggml_type)
    if entry is None:
        return n, None, None, f"unknown ggml_type {ggml_type}"
    _name, elems, nbytes = entry
    if dims and dims[0] % elems:
        return n, (elems, nbytes), None, f"dims[0]={dims[0]} is not a multiple of the block size {elems}"
    if not dims:
        return n, (elems, nbytes), None, "n_dims is 0"
    return n, (elems, nbytes), n // elems * nbytes, None


def int_format(endian: str, version: int) -> str:
    """``struct`` format of one count/length/dim of ``version`` in ``endian`` ("<" or ">")."""
    return endian + ("I" if VERSION_WIDTHS[version] == 4 else "Q")


STRUCT_U32: Dict[str, struct.Struct] = {"<": struct.Struct("<I"), ">": struct.Struct(">I")}


def decode_version(raw: bytes) -> Optional[Tuple[int, str]]:
    """``(version, endian)`` from the 4 version bytes, by ggml's rule, or ``None`` if unusable.

    A little-endian file reads 1..3. A big-endian file reads as a little-endian value whose low 16
    bits are zero (gguf.cpp:482-491); its swapped value must then be 2 or 3 (FORMAT "Versions", E3).
    """
    (little,) = struct.unpack("<I", raw)
    if little in VERSION_WIDTHS:
        return little, "<"
    if little & 0xFFFF == 0:
        (big,) = struct.unpack(">I", raw)
        if big in BIG_ENDIAN_VERSIONS:
            return big, ">"
    return None
