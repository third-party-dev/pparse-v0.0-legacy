"""joblib inline numpy arrays in a pickle stream (TASK-101, FORMAT-joblib.md).

joblib pickles a ``joblib.numpy_pickle.NumpyArrayWrapper`` object instead of each numpy array
and writes the array right after the wrapper's ``BUILD`` opcode:

- numeric/fixed-size dtypes: one pad-count byte ``n``, ``n`` bytes of ``0xFF`` (so the data
  starts on a ``numpy_array_alignment_bytes`` boundary of the stream, 16 since joblib 1.2), then
  the raw bytes in the wrapper's ``order``. joblib <= 1.1 wrappers (no alignment attribute) and
  wrappers written to non-seekable files (alignment ``None``) have no pad byte;
- object dtypes: a complete nested pickle stream (protocol 5) holding the array, no pad byte.

On load joblib replaces the wrapper on the VM stack with the array; this module does the same
with a ``JoblibArrayNode`` that describes the bytes, never reading them. Everything here works
on values the interpreter already holds: nothing is imported, called or unpickled.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

import thirdparty.pparse.lib as pparse

WRAPPER = ("joblib.numpy_pickle", "NumpyArrayWrapper")
LEGACY_WRAPPERS = {
    ("joblib.numpy_pickle_compat", "NDArrayWrapper"),  # joblib < 0.10: data in a companion .npy file
    ("joblib.numpy_pickle", "NDArrayWrapper"),
    ("joblib.numpy_pickle_compat", "ZNDArrayWrapper"),  # joblib < 0.10 compressed (ZF): companion .z file
}
MAX_NDIM = 64
MAX_ITEMSIZE = 1 << 24
PAD_FILL = 0xFF

# numpy dtype code -> registry dtype name (decision-2); None when the registry has no name.
_REGISTRY = {
    "b1": "BOOL",
    "i1": "I8",
    "u1": "U8",
    "i2": "I16",
    "u2": "U16",
    "i4": "I32",
    "u4": "U32",
    "i8": "I64",
    "u8": "U64",
    "f2": "F16",
    "f4": "F32",
    "f8": "F64",
}
_CODE = re.compile(r"^([a-zA-Z])(\d*)$")


def _name(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value).strip()


def wrapper_kind(obj: Any) -> Optional[str]:
    """``"array"`` for a NumpyArrayWrapper call node, ``"legacy"`` for an old wrapper, else None."""
    from thirdparty.pparse.lazy.pickle.node import CallNode

    if not isinstance(obj, CallNode):
        return None
    pair = (_name(obj.module), _name(obj.function))
    if pair == WRAPPER:
        return "array"
    if pair in LEGACY_WRAPPERS:
        return "legacy"
    return None


def _unsupported(msg: str, node: Any) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(f"joblib array wrapper: {msg}", offset=node.tell())


def _dtype(dt: Any, node: Any) -> Dict[str, Any]:
    """Describe a pickled ``numpy.dtype(code, align, copy)`` call node from its args and BUILD state."""
    from thirdparty.pparse.lazy.pickle.node import CallNode

    if not isinstance(dt, CallNode) or (_name(dt.module), _name(dt.function)) not in (
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "dtype"),
        ("numpy._core.multiarray", "dtype"),
    ):
        raise _unsupported("dtype is not a numpy.dtype call", node)
    arg = dt.arg
    code = arg[0] if isinstance(arg, tuple) and arg else None
    if isinstance(code, bytes):
        code = code.decode("ascii", "replace")
    if not isinstance(code, str):
        raise _unsupported(f"dtype code {code!r}", node)
    m = _CODE.match(code)
    if not m:
        raise _unsupported(f"dtype code {code!r}", node)
    state = dt.state if isinstance(dt.state, tuple) else ()
    byteorder = state[1] if len(state) > 1 and state[1] in ("<", ">", "|", "=") else None
    fields = state[4] if len(state) > 4 else None
    elsize = state[5] if len(state) > 5 and isinstance(state[5], int) and not isinstance(state[5], bool) else -1
    flags = state[7] if len(state) > 7 and isinstance(state[7], int) else 0
    letter, digits = m.group(1), m.group(2)
    hasobject = letter == "O" or bool(flags & 1)  # NPY_ITEM_REFCOUNT: the item holds object references
    if elsize > 0:
        itemsize = elsize
    elif digits:
        itemsize = int(digits)
    else:
        raise _unsupported(f"dtype {code!r} without an item size", node)
    if letter == "U" and elsize <= 0:
        itemsize *= 4  # 'U3' is three UCS-4 characters
    if not 0 <= itemsize <= MAX_ITEMSIZE:
        raise _unsupported(f"item size {itemsize}", node)
    key = f"{letter}{itemsize}" if letter in "biuf" else None
    return {
        "dtype": code,
        "type": _REGISTRY.get(key) if key and fields is None else None,
        "byteorder": byteorder,
        "itemsize": itemsize,
        "structured": fields is not None,
        "hasobject": hasobject,
    }


def describe(wrapper: Any, node: Any) -> Dict[str, Any]:
    """Read dtype, shape and order from a NumpyArrayWrapper's BUILD state (data only).

    Raises:
        UnsupportedFormatException: If a field is missing or impossible (hostile or unknown layout).
    """
    state = wrapper.state
    if not isinstance(state, dict):
        raise _unsupported("BUILD state is not a dict", node)
    shape = state.get("shape")
    if not isinstance(shape, tuple) or len(shape) > MAX_NDIM:
        raise _unsupported(f"shape {shape!r}", node)
    if any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape):
        raise _unsupported(f"shape {shape!r}", node)
    order = state.get("order")
    if isinstance(order, bytes):
        order = order.decode("ascii", "replace")
    if order not in ("C", "F"):
        raise _unsupported(f"order {order!r}", node)
    info = _dtype(state.get("dtype"), node)
    count = 1
    for d in shape:
        count *= d  # Python ints: no overflow
    align = state.get("numpy_array_alignment_bytes", None) if "numpy_array_alignment_bytes" in state else None
    if align is not None and (not isinstance(align, int) or isinstance(align, bool) or not 1 <= align <= 255):
        raise _unsupported(f"alignment {align!r}", node)
    subclass = state.get("subclass")
    info.update(
        {
            "shape": list(shape),
            "order": order,
            "elem_count": count,
            "nbytes": None if info["hasobject"] else count * info["itemsize"],
            "alignment": align,
            "has_alignment_field": "numpy_array_alignment_bytes" in state,
            "subclass": ".".join(_name(p) for p in subclass) if isinstance(subclass, tuple) else None,
            "allow_mmap": state.get("allow_mmap"),
        }
    )
    return info


def pad_region(offset: int, raw: bytes, base: int, align: int) -> Dict[str, Any]:
    """Describe the pad-count byte and the fill after it (``raw`` holds both).

    Kind ``padding`` only when every fill byte is 0xFF and the data then starts on an
    ``align`` boundary of the stream (both as joblib writes them); otherwise ``opaque``.
    """
    count = raw[0]
    fill = raw[1:]
    data_at = offset + 1 + count
    checks = all(b == PAD_FILL for b in fill) and (data_at - base) % align == 0
    return {
        "kind": "padding" if checks else "opaque",
        "name": "joblib array alignment (count byte + fill)",
        "offset": offset,
        "length": 1 + count,
        "alignment": align,
        "fill": PAD_FILL,
        "evidence": (
            "pad count byte, 0xFF fill, data aligned to the stream (joblib numpy_pickle.write_array; E3 on samples)"
            if checks
            else "pad count byte from joblib layout; fill bytes or alignment do not match what joblib writes"
        ),
    }

