"""Huawei Ascend OM constants. Layouts and evidence: docs/formats/FORMAT-om.md."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

IMOD = b"IMOD"  # MODEL_FILE_MAGIC_NUM 0x444F4D49 (parser_types.cc)
PICO = b"PICO"  # DaVinci SVP container (Netron om.js)
HEADER_SIZE = 256  # MODEL_FILE_HEAD_LEN: "The value is fixed at 256" (types.h ModelFileHeader)
VERSION_2 = 0x20000000  # from this version on the header has model_num (Netron; E3 on the samples)
KERNEL_MAGIC = 0x5D776EFD  # record head of a TBE kernel store (E4: the records tile the partition)
MAX_PARTITIONS = 32  # Netron's sanity bound: type < 32, each type once
PICO_HEADER = 32

# (name, struct format, offset) of ModelFileHeader, types.h of Ascend metadef (E5) up to platform_type; the
# fields after it are Netron's reading of the reserved bytes (E2, E3 for model_length).
HEADER_V2 = (
    ("magic", "4s", 0x00), ("headsize", "I", 0x04), ("version", "I", 0x08), ("checksum", "64s", 0x0C), ("length", "I", 0x4C),
    ("is_encrypt", "B", 0x50), ("is_checksum", "B", 0x51), ("modeltype", "B", 0x52), ("genmode", "B", 0x53), ("name", "32s", 0x54),
    ("ops", "I", 0x74), ("userdefineinfo", "32s", 0x78), ("om_ir_version", "I", 0x98), ("model_num", "I", 0x9C),
    ("platform_version", "20s", 0xA0), ("platform_type", "B", 0xB4), ("model_length", "Q", 0xB8), ("need_check_os_cpu_info", "B", 0xC0),
    ("is_unknow_model", "B", 0xC1),
)  # fmt: skip
# Before VERSION_2 there is no model_num: platform_version and platform_type start 4 bytes earlier (types.h; E3 on 3 HiAI
# samples, whose platform_version starts at 0x9C). The rest is reserved there.
HEADER_V1 = tuple(
    (name, fmt, offset - 4 if offset > 0x98 else offset) for name, fmt, offset in HEADER_V2 if name not in ("model_num", "model_length", "need_check_os_cpu_info", "is_unknow_model")
)

# ModelPartitionType: 0-4 from types.h (E5), the others from Netron om.js (E2).
PARTITIONS: Dict[int, str] = {
    0: "MODEL_DEF", 1: "WEIGHTS_DATA", 2: "TASK_INFO", 3: "TBE_KERNELS", 4: "CUST_AICPU_KERNELS", 5: "DEVICE_CONFIG",
    6: "FLOW_MODEL", 7: "FLOW_SUBMODEL", 8: "MODEL_INOUT_INFO", 9: "STATIC_TASK_DESC", 10: "DYNAMIC_TASK_DESC", 11: "TASK_PARAM",
    12: "TILING_DATA", 20: "PRE_MODEL_DESC", 21: "PRE_MODEL_SQE", 22: "PRE_KERNEL_ARGS", 23: "PRE_MODEL_DESC_EXTEND", 24: "BUNDLE_MODEL_INFO",
}  # fmt: skip


class Partition:
    MODELDEF: int = 0
    WEIGHTDEF: int = 1
    TASKDEF: int = 2
    TBE_KERNELS: int = 3
    CUST_AICPU_KERNELS: int = 4
    DEVICE_CONFIG: int = 5


# ge.proto.DataType (ge_ir.proto, E5; 27-31 from Netron's newer table, E2) -> (pparse dtype, bytes per element).
DTYPES: Dict[int, Tuple[str, Optional[str], Optional[int]]] = {
    0: ("DT_UNDEFINED", None, None), 1: ("DT_FLOAT", "F32", 4), 2: ("DT_FLOAT16", "F16", 2), 3: ("DT_INT8", "I8", 1),
    4: ("DT_UINT8", "U8", 1), 5: ("DT_INT16", "I16", 2), 6: ("DT_UINT16", "U16", 2), 7: ("DT_INT32", "I32", 4), 8: ("DT_INT64", "I64", 8),
    9: ("DT_UINT32", "U32", 4), 10: ("DT_UINT64", "U64", 8), 11: ("DT_BOOL", "BOOL", 1), 12: ("DT_DOUBLE", "F64", 8),
    13: ("DT_STRING", None, None), 14: ("DT_DUAL_SUB_INT8", None, None), 15: ("DT_DUAL_SUB_UINT8", None, None),
    16: ("DT_COMPLEX64", "C64", 8), 17: ("DT_COMPLEX128", "C128", 16), 18: ("DT_QINT8", "I8", 1), 19: ("DT_QINT16", "I16", 2),
    20: ("DT_QINT32", "I32", 4), 21: ("DT_QUINT8", "U8", 1), 22: ("DT_QUINT16", "U16", 2), 23: ("DT_RESOURCE", None, None),
    24: ("DT_STRING_REF", None, None), 25: ("DT_DUAL", None, None), 26: ("DT_VARIANT", None, None), 27: ("DT_BF16", "BF16", 2),
    28: ("DT_INT4", "I4", None), 29: ("DT_UINT1", None, None), 30: ("DT_INT2", None, None), 31: ("DT_UINT2", None, None),
}  # fmt: skip

# ge::DataType of the C++ runtime (metadef/inc/external/graph/types.h, E5), used by MODEL_INOUT_INFO. Not the proto enum.
RUNTIME_DTYPES: Dict[int, Tuple[str, Optional[str], Optional[int]]] = {
    0: ("DT_FLOAT", "F32", 4), 1: ("DT_FLOAT16", "F16", 2), 2: ("DT_INT8", "I8", 1), 3: ("DT_INT32", "I32", 4), 4: ("DT_UINT8", "U8", 1),
    6: ("DT_INT16", "I16", 2), 7: ("DT_UINT16", "U16", 2), 8: ("DT_UINT32", "U32", 4), 9: ("DT_INT64", "I64", 8), 10: ("DT_UINT64", "U64", 8),
    11: ("DT_DOUBLE", "F64", 8), 12: ("DT_BOOL", "BOOL", 1), 16: ("DT_COMPLEX64", "C64", 8), 17: ("DT_COMPLEX128", "C128", 16),
}  # fmt: skip
# ge::Format (same header, E5); the first values only, others are reported by number.
FORMATS: Dict[int, str] = {0: "NCHW", 1: "NHWC", 2: "ND", 3: "NC1HWC0", 4: "FRACTAL_Z", 29: "FRACTAL_NZ", 30: "NCDHW"}
# MODEL_INOUT_INFO record kinds (E3 on 1 sample: the input and the output of yolov5su.om); other kinds stay raw.
INOUT_KINDS: Dict[int, str] = {0: "inputs", 1: "outputs"}
INOUT_TENSOR = 32  # u64 size, u32 format, u32 dtype, u32 name_len, u32 dims_len, u32 dims_v2_len, u32 shape_range_len
