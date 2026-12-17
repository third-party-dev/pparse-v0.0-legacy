"""The parametric ``nnr-deepcabac`` codec: the payload of one MPEG NNR data unit as tensor values.

Parameters (from ``lazy/nnr`` unit headers, built by ``view/nnr.py``):

``tensors``
    ``[rows, columns]`` of every tensor, in coded order (``rows * columns`` elements).
``quantized``
    True for FLOAT and BLOCK units (output float32); False for INT (output int32).
``unary_flags``
    Number of greater-than flags.
``prefix_shifts``
    Optional, 32 (default) or 31: see ``Decoder.levels``.
``dependent``, ``scan_order``
    From the unit header.
``qp_density``, ``quantization_parameter``
    From the parameter set; each float tensor codes an offset to the latter.
``codebook``, ``codebook_zero``
    Optional, for the last tensor of the unit.
``profile``, ``parent``
    Optional: ``general_profile_idc``, and whether the unit names a parent node (profile 1 only).
``below``, ``history``
    Optional, profile 1: a list with one entry per tensor, ``None`` or (for ``below``) the int32
    little-endian levels of the previous update and (for ``history``) one byte per element, non-zero
    where an earlier update changed it.
``levels``
    Optional: True returns the int32 levels instead of the values.

The output is the tensors' little-endian values back to back.
"""

from __future__ import annotations

import sys
from array import array
from typing import Any, Dict, Optional

from thirdparty.pparse.lib.codecs import Codec
from thirdparty.pparse.lib.exceptions import UnsupportedFormatException

from .decoder import Decoder

MAX_ELEMENTS = 1 << 26  # elements decoded by one call; decoding is pure Python


class DeepCabacCodec(Codec):
    name = "nnr-deepcabac"
    parametric = True

    def decompress(self, raw: bytes, params: Optional[Dict[str, Any]] = None) -> bytes:
        if not params:
            raise UnsupportedFormatException("nnr-deepcabac needs its unit parameters")
        tensors = [(int(rows), int(columns)) for rows, columns in params["tensors"]]
        elements = sum(rows * columns for rows, columns in tensors)
        if any(rows < 0 or columns < 0 for rows, columns in tensors) or elements > MAX_ELEMENTS:
            raise UnsupportedFormatException(f"nnr-deepcabac: {elements} elements exceed {MAX_ELEMENTS}")
        flags = int(params["unary_flags"])
        if not 0 <= flags <= 256:
            raise UnsupportedFormatException(f"nnr-deepcabac: {flags} greater-than flags")
        prefix_shifts = int(params.get("prefix_shifts", 32))
        if prefix_shifts not in (31, 32):
            raise UnsupportedFormatException(f"nnr-deepcabac: prefix_shifts {prefix_shifts}")
        profile, parent = int(params.get("profile", 0)), int(params.get("parent", 0))
        decoder = Decoder(raw)
        out = bytearray()
        for index, (rows, columns) in enumerate(tensors):
            under, changed = (self._entry(params, key, index) for key in ("below", "history"))
            if under is not None:
                if len(under) != 4 * rows * columns:
                    raise UnsupportedFormatException("nnr-deepcabac: the earlier levels have another size")
                under = array("i", under)
                if sys.byteorder == "big":
                    under.byteswap()
            if changed is not None and len(changed) != rows * columns:
                raise UnsupportedFormatException("nnr-deepcabac: the history has another size")
            step = None
            if params["quantized"]:
                density = int(params["qp_density"])
                qp = int(params["quantization_parameter"]) + decoder.signed_bypass(6 + density)
                unit = 1 << density
                step = (unit + (qp & (unit - 1))) * 2.0 ** ((qp >> density) - density)
            book = params.get("codebook") if index == len(tensors) - 1 else None
            limits = None
            if book is not None:
                zero = int(params["codebook_zero"])
                if not 0 <= zero < len(book):
                    raise UnsupportedFormatException("nnr-deepcabac: codebook zero offset is outside the codebook")
                limits = (len(book), zero)
            levels = decoder.levels(
                rows, columns, flags, int(params["dependent"]), int(params["scan_order"]), prefix_shifts,
                profile, parent, limits, under, changed,
            )
            if step is None or params.get("levels"):
                values = levels
            else:
                if book is not None:
                    if levels and not 0 <= zero + min(levels) <= zero + max(levels) < len(book):
                        raise UnsupportedFormatException("nnr-deepcabac: level outside the codebook")
                    levels = [book[level + zero] for level in levels]
                try:
                    values = array("f", (level * step for level in levels))
                except OverflowError as e:
                    raise UnsupportedFormatException("nnr-deepcabac: value does not fit float32") from e
            if sys.byteorder == "big":
                values.byteswap()
            out += values.tobytes()
        decoder.terminate()
        return bytes(out)

    @staticmethod
    def _entry(params: Dict[str, Any], key: str, index: int) -> Optional[bytes]:
        entries = params.get(key)
        return None if entries is None else entries[index]
