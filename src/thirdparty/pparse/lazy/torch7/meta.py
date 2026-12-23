"""Torch7 serialization constants (``File.lua``, ``THDiskFile.c``). See docs/formats/FORMAT-torch.md."""

from __future__ import annotations

import re
from typing import Optional, Tuple

NIL, NUMBER, STRING, TABLE, TORCH, BOOLEAN, FUNCTION, LEGACY_RECUR_FUNCTION, RECUR_FUNCTION = range(9)
FUNCTIONS = (FUNCTION, LEGACY_RECUR_FUNCTION, RECUR_FUNCTION)

MAX_DIMS = 255  # Torch7 has no limit; no real tensor comes near it
MAX_NAME = 1024  # class names and "V <n>"
MAX_NUMBER = 64  # one number written as text

# element kind of a class name -> (dtype, bytes); a Long is as wide as the writer's ``long``
_ELEMENTS = {
    "Byte": ("U8", 1), "Char": ("I8", 1), "Short": ("I16", 2), "Int": ("I32", 4), "Long": ("I64", 8),
    "Half": ("F16", 2), "Float": ("F32", 4), "Double": ("F64", 8), "": ("F32", 4),
}  # fmt: skip
_ARRAY = re.compile(r"torch\.(Cuda|Cl)?(Byte|Char|Short|Int|Long|Half|Float|Double|)(Tensor|Storage)\Z")
CLASS_NAME = re.compile(rb"[A-Za-z_][\w\-]*(\.[A-Za-z_][\w\-]*)*\Z")


def array_class(name: str) -> Optional[Tuple[str, str, int]]:
    """``torch.CudaIntStorage`` -> ``("Storage", "I32", 4)``; ``None`` for other classes.

    ``torch.CudaTensor`` holds floats. A bare ``torch.Tensor`` never appears in a file.
    """
    match = _ARRAY.match(name)
    if match is None or not (match.group(1) or match.group(2)):
        return None
    dtype, width = _ELEMENTS[match.group(2)]
    return match.group(3), dtype, width
