#!/usr/bin/env python3

# gguf/meta.py
# Note: gguf lazy parser _initially_ written by LLM. 

"""
Reference: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

class Gguf:
    MAGIC = b"GGUF"
    DEFAULT_ALIGNMENT = 32

    # metadata value types (gguf_metadata_value_type)
    VT_UINT8 = 0
    VT_INT8 = 1
    VT_UINT16 = 2
    VT_INT16 = 3
    VT_UINT32 = 4
    VT_INT32 = 5
    VT_FLOAT32 = 6
    VT_BOOL = 7
    VT_STRING = 8
    VT_ARRAY = 9
    VT_UINT64 = 10
    VT_INT64 = 11
    VT_FLOAT64 = 12

    # struct format metadata scalar types
    VT_STRUCT = {
        VT_UINT8: "<B",
        VT_INT8: "<b",
        VT_UINT16: "<H",
        VT_INT16: "<h",
        VT_UINT32: "<I",
        VT_INT32: "<i",
        VT_FLOAT32: "<f",
        VT_BOOL: "<?",
        VT_UINT64: "<Q",
        VT_INT64: "<q",
        VT_FLOAT64: "<d",
    }

class GgmlType:
    """
    gguf_type enum from ggml/ggml.h
    """

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    # 4, 5 removed upstream (were Q4_2, Q4_3)
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    # 31 .. 33 removed upstream (were Q4_0_4_4, Q4_0_4_8, Q4_0_8_8)
    TQ1_0 = 34
    TQ2_0 = 35

    NAMES = {
        F32: "F32",
        F16: "F16",
        Q4_0: "Q4_0",
        Q4_1: "Q4_1",
        # 4, 5 removed upstream (were Q4_2, Q4_3)
        Q5_0: "Q5_0",
        Q5_1: "Q5_1",
        Q8_0: "Q8_0",
        Q8_1: "Q8_1",
        Q2_K: "Q2_K",
        Q3_K: "Q3_K",
        Q4_K: "Q4_K",
        Q5_K: "Q5_K",
        Q6_K: "Q6_K",
        Q8_K: "Q8_K",
        IQ2_XXS: "IQ2_XXS",
        IQ2_XS: "IQ2_XS",
        IQ3_XXS: "IQ3_XXS",
        IQ1_S: "IQ1_S",
        IQ4_NL: "IQ4_NL",
        IQ3_S: "IQ3_S",
        IQ2_S: "IQ2_S",
        IQ4_XS: "IQ4_XS",
        I8: "I8",
        I16: "I16",
        I32: "I32",
        I64: "I64",
        F64: "F64",
        IQ1_M: "IQ1_M",
        BF16: "BF16",
        # 31 .. 33 removed upstream (were Q4_0_4_4, Q4_0_4_8, Q4_0_8_8)
        TQ1_0: "TQ1_0",
        TQ2_0: "TQ2_0",
    }

    STTYPES = {
        F32: "F32",
        F16: "F16",
        F64: "F64",
        BF16: "BF16",
        I8: "I8",
        I16: "I16",
        I32: "I32",
        I64: "I64",
    }

    ELEM_SIZE = {
        F32: 4,
        F16: 2,
        F64: 8,
        BF16: 2,
        I8: 1,
        I16: 2,
        I32: 4,
        I64: 8,
    }

    BLOCK_SIZE = {
        F32: (1, 4),
        F16: (1, 2),
        F64: (1, 8),
        BF16: (1, 2),
        I8: (1, 1),
        I16: (1, 2),
        I32: (1, 4),
        I64: (1, 8),
        Q4_0: (32, 2 + 16),
        Q4_1: (32, 2 + 2 + 16),
        Q5_0: (32, 2 + 4 + 16),
        Q5_1: (32, 2 + 2 + 4 + 16),
        Q8_0: (32, 2 + 32),
        Q8_1: (32, 4 + 4 + 32),
        Q2_K: (256, 2 + 2 + 16 + 64),
        Q3_K: (256, 32 + 64 + 12 + 2),
        Q4_K: (256, 2 + 2 + 12 + 128),
        Q5_K: (256, 2 + 2 + 12 + 32 + 128),
        Q6_K: (256, 128 + 64 + 16 + 2),
        Q8_K: (256, 4 + 256 + 2 * 16),
        IQ2_XXS: (256, 2 + 2 * 32),
        IQ2_XS: (256, 2 + 2 * 32 + 8),
        IQ3_XXS: (256, 2 + 3 *32),
        IQ1_S: (256, 2 + 24 + 32),
        IQ4_NL: (32, 2 + 16),
        IQ3_S: (256, 2 + 13 * 8),
        IQ2_S: (256, 2 + 32 + 32 + 16),
        IQ4_XS: (256, 2 + 2 + 128 + 4),
        IQ1_M: (256, 24 + 16 + 16),
        TQ1_0: (256, 2 + 54),
        TQ2_0: (256, 2 + 64),
    }