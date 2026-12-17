"""PaddlePaddle constants shared by the tensor-stream parser, the group parser and the views.

Evidence levels (E1-E5) refer to docs/formats/FORMAT-paddle.md.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# ``VarType.Type`` value -> (pparse dtype name, item size in bytes). Enum values are from framework.proto
# (v3.4.0). Confirmed on bytes (E3: generated one-record streams whose length is numel x itemsize):
# 0, 3, 4, 5, 20, 21, 22, 23. The others are from the schema (E5) only.
DTYPES: Dict[int, Tuple[str, int]] = {
    0: ("BOOL", 1),
    1: ("I16", 2),
    2: ("I32", 4),
    3: ("I64", 8),
    4: ("F16", 2),
    5: ("F32", 4),
    6: ("F64", 8),
    19: ("U64", 8),  # SIZE_T
    20: ("U8", 1),
    21: ("I8", 1),
    22: ("BF16", 2),
    23: ("C64", 8),
    24: ("C128", 16),
    32: ("F8_E4M3", 1),  # FP8_E4M3FN
    33: ("F8_E5M2", 1),
    36: ("U16", 2),
    37: ("U32", 4),
    38: ("U64", 8),
}

# Largest TensorDesc protobuf a record may carry (real ones are 4-11 bytes; E4).
MAX_DESC_SIZE = 4096
# Most LoD levels a record may declare (0 in every sample; the writer allows few).
MAX_LOD_LEVEL = 8
# Largest tensor rank accepted (dims count); a bound against hostile descriptors.
MAX_RANK = 64

# Variable types that are not parameters (``VarType.Type``): FEED_MINIBATCH, FETCH_LIST, RAW.
NON_PARAMETER_VAR_TYPES = frozenset({9, 10, 17})


def dtype_info(code: int) -> Optional[Tuple[str, int]]:
    """``(name, itemsize)`` for a ``VarType.Type`` value, ``None`` when it is not a storable dtype."""
    return DTYPES.get(code)


def element_count(dims: "list[int]") -> Optional[int]:
    """Product of ``dims`` (Python ints, no overflow); ``None`` for a dynamic (negative) or oversized shape."""
    if len(dims) > MAX_RANK:
        return None
    count = 1
    for dim in dims:
        if dim < 0:
            return None
        count *= dim
    return count
