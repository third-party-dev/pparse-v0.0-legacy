"""States of MPEG NNR streams: one unit per run (docs/formats/FORMAT-nnr.md).

The root value holds ``profile``, ``indexed_reference``, ``parent_signalling``, ``units``, ``pending`` (the unit the data stops in,
with the header fields read so far), ``opaque_suffix`` (bytes after a unit that cannot be framed) and
``problems``. Offsets are relative to the extraction. Payloads are never loaded.
"""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

from . import header, meta
from .bits import BitReader, Invalid, OutOfBits

FIRST_WINDOW = 4096


class NnrState(pparse.State):
    """Base state of the nnr parser."""


class NnrComplete(NnrState, pparse.CompleteState):
    """Terminal state."""


def _parse_header(data: bytes, unit: dict, stream: dict) -> None:
    """Fill ``unit`` from its first bytes. Raises ``OutOfBits`` when ``data`` stops inside the header."""
    for key in [k for k in unit if k not in ("index", "offset")]:
        del unit[key]
    bits = BitReader(data)
    header.unit_start(bits, unit)
    parse = header.PARSERS.get(unit["type"])
    try:
        if parse is None:
            raise header.Opaque(f"{unit['type_name']} units are not parsed")
        parse(bits, unit, stream)
    except header.Opaque as reason:
        unit["opaque_reason"] = str(reason)
    except Invalid as reason:
        unit["opaque_reason"] = str(reason)
        stream["problem"] = f"unit {unit['index']}: {reason}"
    # An unparsed unit keeps only the common header apart from the payload.
    opaque = "opaque_reason" in unit
    start = (3 if unit["partial_data_counter"] is None else 4) + (2 if data[0] & 0x80 else 0)
    unit["header_length"] = start if opaque else (bits.pos + 7) // 8


class NnrUnit(NnrState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        window = SourceWindow(ctx.parser().source())
        reader = ctx.reader()
        at = reader.tell()
        offset = at - reader.start()
        first = window.read(at, 4)

        if not first:
            if root["units"] and window.ends_at(at):
                root["pending"] = None
                ctx._next_state(NnrComplete)
                return pparse.ASCEND
            raise ctx.not_enough(4, 0, "NNR unit")
        if not root["units"] and not meta.START.startswith(first[:3]):
            raise pparse.UnsupportedFormatException("Not an NNR start unit")
        size_bytes = 4 if first[0] & 0x80 else 2
        if len(first) < size_bytes:
            raise ctx.not_enough(size_bytes, len(first), "NNR unit size")
        size = int.from_bytes(first[:size_bytes], "big") & ((1 << (8 * size_bytes - 1)) - 1)

        if size < size_bytes + 1 or len(root["units"]) >= meta.MAX_UNITS:
            if not root["units"]:
                raise pparse.UnsupportedFormatException(f"Invalid NNR unit size {size}")
            left = window.remaining(at)
            if left is None:
                raise ctx.not_enough(1, 0, "end of the file")
            why = f"unit size {size}" if size < size_bytes + 1 else "unit limit reached"
            root["opaque_suffix"] = {"offset": offset, "length": left, "reason": why}
            root["problems"].append(f"unit {len(root['units'])}: {why}")
            root["pending"] = None
            ctx._next_state(NnrComplete)
            return pparse.ASCEND

        unit: dict = {"index": len(root["units"]), "offset": offset}
        stream = {key: root[key] for key in ("profile", "indexed_reference", "parent_signalling")}
        want = min(size, FIRST_WINDOW)
        while True:
            data = window.read(at, want)
            try:
                _parse_header(data, unit, stream)
                break
            except OutOfBits:
                if len(data) < want:
                    root["pending"] = unit
                    raise ctx.not_enough(want, len(data), "NNR unit header")
                if want >= min(size, meta.MAX_HEADER):
                    short = f"header runs past {'the unit' if want == size else 'the header limit'}"
                    unit.update(opaque_reason=short, header_length=(3 if unit.get("partial_data_counter") is None else 4)
                                + size_bytes - 2)
                    stream["problem"] = f"unit {unit['index']}: {short}"
                    break
                want = min(size, meta.MAX_HEADER, want * 8)

        if not root["units"]:
            if unit["type"] != meta.STR or size != 4 or unit.get("profile") not in meta.PROFILES:
                raise pparse.UnsupportedFormatException("Not an NNR start unit")

        # The payload is skipped unread: only its last byte has to exist.
        if not window.read(at + size - 1, 1):
            root["pending"] = unit
            raise ctx.not_enough(size, len(data), f"NNR unit {unit['index']}")

        if unit["type"] == meta.STR and not root["units"]:
            root["profile"] = unit["profile"]
        if unit.get("topology_indexed_reference"):
            root["indexed_reference"] = 1
        if unit.get("parent_signalling"):
            root["parent_signalling"] = 1
        if "problem" in stream:
            root["problems"].append(stream["problem"])
        root["units"].append(unit)
        root["pending"] = None
        ctx.skip(size)
        return pparse.AGAIN
