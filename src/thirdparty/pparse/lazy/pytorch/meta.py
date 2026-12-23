"""PyTorch constants. Layouts and evidence: docs/formats/FORMAT-pytorch.md."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# The first two pickles of a legacy torch.save stream: MAGIC_NUMBER as LONG1, then PROTOCOL_VERSION 1001.
LEGACY_SIGNATURE = bytes.fromhex("80028a0a6cfc9c46f9206aa850192e")
LEGACY_PROTOCOL = 1001
LEGACY_PICKLES = 5  # magic, protocol, system info, the object, the list of storage keys
MOBILE_IDENTIFIER = b"PTMF"  # FlatBuffers file identifier at 4

# torch dtype name -> (pparse dtype, bytes per element as PyTorch counts them). The packed 4-bit pair
# (float4_e2m1fn_x2), the packed bits types and the packed quantized types hold several values per element.
DTYPES: Dict[str, Tuple[str, int]] = {
    "uint8": ("U8", 1), "int8": ("I8", 1), "int16": ("I16", 2), "int32": ("I32", 4), "int64": ("I64", 8),
    "uint16": ("U16", 2), "uint32": ("U32", 4), "uint64": ("U64", 8),
    "float16": ("F16", 2), "float32": ("F32", 4), "float64": ("F64", 8), "bfloat16": ("BF16", 2), "bool": ("BOOL", 1),
    "complex32": ("C32", 4), "complex64": ("C64", 8), "complex128": ("C128", 16), "bcomplex32": ("BC32", 4),
    "float8_e4m3fn": ("F8_E4M3", 1), "float8_e4m3fnuz": ("F8_E4M3FNUZ", 1), "float8_e5m2": ("F8_E5M2", 1),
    "float8_e5m2fnuz": ("F8_E5M2FNUZ", 1), "float8_e8m0fnu": ("F8_E8M0", 1), "float8_e5m3fnu": ("F8_E5M3FNU", 1),
    "float4_e2m1fn_x2": ("F4_E2M1_X2", 1),
    "bits1x8": ("BITS1X8", 1), "bits2x4": ("BITS2X4", 1), "bits4x2": ("BITS4X2", 1), "bits8": ("BITS8", 1), "bits16": ("BITS16", 2),
    "qint8": ("I8", 1), "quint8": ("U8", 1), "qint32": ("I32", 4), "quint4x2": ("QU4X2", 1), "quint2x4": ("QU2X4", 1),
}  # fmt: skip

STORAGE_DTYPES: Dict[str, Optional[str]] = {
    "FloatStorage": "float32", "DoubleStorage": "float64", "HalfStorage": "float16", "BFloat16Storage": "bfloat16",
    "CharStorage": "int8", "ShortStorage": "int16", "IntStorage": "int32", "LongStorage": "int64", "ByteStorage": "uint8",
    "BoolStorage": "bool", "ComplexFloatStorage": "complex64", "ComplexDoubleStorage": "complex128",
    "QInt8Storage": "qint8", "QUInt8Storage": "quint8", "QInt32Storage": "qint32",
    "QUInt4x2Storage": "quint4x2", "QUInt2x4Storage": "quint2x4",
    "UntypedStorage": None,  # counted in bytes; the tensor names its dtype (_rebuild_tensor_v3)
}  # fmt: skip

# c10::ScalarType, as torch.export JSON (which adds 1) and mobile FlatBuffers number the dtypes.
SCALAR_TYPES = (
    "uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64", "complex32", "complex64", "complex128",
    "bool", "qint8", "quint8", "qint32", "bfloat16", "quint4x2", "quint2x4", "bits1x8", "bits2x4", "bits4x2", "bits8", "bits16",
    "float8_e5m2", "float8_e4m3fn", "float8_e5m2fnuz", "float8_e4m3fnuz", "uint16", "uint32", "uint64",
)  # fmt: skip
SCALAR_TYPES_BY_ID = {**dict(enumerate(SCALAR_TYPES)), 44: "float8_e8m0fnu", 45: "float4_e2m1fn_x2"}
# torch/_export/serde/schema.py numbers its own enum; it is not c10::ScalarType.
EXPORT_TYPES = {
    1: "uint8", 2: "int8", 3: "int16", 4: "int32", 5: "int64", 6: "float16", 7: "float32", 8: "float64", 9: "complex32",
    10: "complex64", 11: "complex128", 12: "bool", 13: "bfloat16", 28: "uint16", 29: "float8_e4m3fn", 30: "float8_e5m2",
    31: "float8_e4m3fnuz", 32: "float8_e5m2fnuz",
}  # fmt: skip


class PT:
    """Fields of ``_rebuild_tensor*`` arguments and of a storage's persistent id."""

    PKL_STTYPE_MAP: Dict[str, str] = {f"torch.{name}": DTYPES[dtype][0] for name, dtype in STORAGE_DTYPES.items() if dtype}

    PERSID_CALL: int = 0
    OFFSET: int = 1
    SIZE: int = 2
    STRIDE: int = 3

    TYPE_TAG: int = 0
    TYPE_NAME: int = 1
    DATA_KEY: int = 2
    DATA_DEST: int = 3
    ELEM_CNT: int = 4
    VIEW: int = 5
