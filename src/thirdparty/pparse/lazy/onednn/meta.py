"""Constants for the oneDNN Graph API dump. See docs/formats/FORMAT-onednn.md."""

# Top-level keys, in the order the writer emits them (graph.cpp serialize). E5 (writer) + E3 (289 dumps).
TOP_KEYS = (
    "version",
    "engine_kind",
    "fpmath_mode",
    "fpmath_mode_apply_to_int",
    "deterministic",
    "input_ports",
    "output_ports",
    "graph",
)
ENGINE_KINDS = ("cpu", "gpu")
# Keys of an op object and of a logical tensor (op.hpp save, value.hpp save). `attrs` is optional (1 of 1358 ops).
OP_KEYS = ("id", "name", "kind", "attrs", "inputs", "outputs")
TENSOR_KEYS = ("id", "dtype", "shape", "stride", "layout_type", "property_type")
ATTR_TYPES = ("bool", "s64", "f32", "f32[]", "s64[]", "string")
# `[-1]` written for an unknown shape or stride (value.hpp:181-188).
UNKNOWN = [-1]

# oneDNN dtype string -> pparse dtype registry name (lib/tensor.py). s4/u4 have no registry entry yet.
DTYPES = {
    "f32": "F32",
    "f16": "F16",
    "bf16": "BF16",
    "f8_e4m3": "F8_E4M3",
    "f8_e5m2": "F8_E5M2",
    "s8": "I8",
    "u8": "U8",
    "s4": "I4",
    "u4": "U4",
    "s32": "I32",
    "s64": "I64",
    "boolean": "BOOL",
    "undef": None,
}
