"""Static reading of numpy arrays in a parsed pickle (nothing is imported or called).

``numpy.ndarray.__reduce__`` pickles an array as ``numpy.core.multiarray._reconstruct(ndarray, (0,), b'b')``
followed by ``BUILD`` with the state ``(version, shape, dtype, fortran_order, data)``. The pickle VM keeps that
as a ``ReduceNode`` whose ``state`` is the tuple; this module reads the tuple. Names are matched as strings, for
both ``numpy.core`` (numpy 1) and ``numpy._core`` (numpy 2). Protocol 2 writes the data as
``_codecs.encode(<latin-1 text>, "latin1")``, which is decoded here; protocol 3+ writes a bytes object, which the
parser may have left unloaded (``defer_bytes``): ``data`` is then a node that reads its range when loaded.

Anything that is not a plain numeric array (object arrays, structured dtypes, unknown layouts) gives ``None``.
See docs/formats/FORMAT-paddle.md (P3).
"""

from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Union

import thirdparty.pparse.lib as pparse

RECONSTRUCT_MODULES = ("numpy.core.multiarray", "numpy._core.multiarray")
# numpy dtype kinds with a fixed item size: b bool, i/u ints, f floats, c complex.
NUMERIC_KINDS = "biufc"


class NdarraySpec(NamedTuple):
    """An array as stored: ``dtype_str`` is a numpy dtype string with byte order (``"<f4"``, ``"|u1"``)."""

    dtype_str: str
    shape: List[int]
    fortran_order: bool
    data: Union[bytes, pparse.Node]

    def itemsize(self) -> int:
        return dtype_itemsize(self.dtype_str) or 0

    def elem_count(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def nbytes(self) -> int:
        """Bytes the shape and dtype call for (Python ints: no overflow)."""
        return self.elem_count() * self.itemsize()


def dtype_itemsize(dtype_str: str) -> Optional[int]:
    """Item size of a numeric numpy dtype string, ``None`` for anything else."""
    text = dtype_str.lstrip("<>|=")
    if len(text) < 2 or text[0] not in NUMERIC_KINDS or not text[1:].isdigit():
        return None
    return int(text[1:])


def _name(node: Any, field: str) -> str:
    value = getattr(node, field, None)
    return value if isinstance(value, str) else ""


def _decode_codecs_encode(call: Any) -> Optional[bytes]:
    """Protocol 2: ``_codecs.encode(text, "latin1")``."""
    if _name(call, "module") != "_codecs" or _name(call, "function") != "encode":
        return None
    arg = call.arg
    if isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[0], str) and arg[1] in ("latin1", "latin-1"):
        try:
            return arg[0].encode("latin-1")
        except UnicodeEncodeError:
            return None
    return None


def _dtype_str(dtype: Any) -> Optional[str]:
    """``"<f4"`` from the ``numpy.dtype('f4', False, True)`` call and its BUILD state ``(3, '<', ...)``."""
    if _name(dtype, "module") != "numpy" or _name(dtype, "function") != "dtype":
        return None
    arg = dtype.arg
    if not isinstance(arg, tuple) or not arg or not isinstance(arg[0], str):
        return None
    code = arg[0]
    state = dtype.state
    order = state[1] if isinstance(state, tuple) and len(state) > 1 and isinstance(state[1], str) else ""
    if code[:1] in "<>|=":
        return code if dtype_itemsize(code) else None
    text = (order or "|") + code
    return text if dtype_itemsize(text) else None


def ndarray_spec(obj: Any) -> Optional[NdarraySpec]:
    """The array a pickled ``numpy.ndarray`` stands for, or ``None``."""
    if _name(obj, "module") not in RECONSTRUCT_MODULES or _name(obj, "function") != "_reconstruct":
        return None
    state = getattr(obj, "state", None)
    if not isinstance(state, tuple) or len(state) != 5 or state[0] != 1:
        return None
    _version, shape, dtype, fortran, data = state
    if not isinstance(shape, tuple) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
        return None
    dtype_str = _dtype_str(dtype)
    if dtype_str is None or not isinstance(fortran, bool):
        return None
    if isinstance(data, (bytes, bytearray)):
        payload: Union[bytes, pparse.Node] = bytes(data)
    elif isinstance(data, pparse.Node) and not hasattr(data, "module"):
        payload = data  # a deferred bytes node: read its range when loaded
    else:
        decoded = _decode_codecs_encode(data)
        if decoded is None:
            return None
        payload = decoded
    return NdarraySpec(dtype_str, list(shape), fortran, payload)


def spec_bytes(spec: NdarraySpec) -> bytes:
    """The array's data bytes (loads a deferred payload)."""
    data = spec.data
    return data.value if isinstance(data, pparse.Node) else data
