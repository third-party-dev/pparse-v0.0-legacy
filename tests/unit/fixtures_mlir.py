"""MLIR bytecode test fixtures: committed samples and a tiny writer for hostile cases.

The committed samples in ``tests/data/mlir`` come from
``tests/labs/mlir/generate.py --fixtures`` (jax 0.12.1 CPU, MLIR24 writer);
``oracle.json`` holds the op list and generic text MLIR printed for each.
Layouts: ``docs/formats/FORMAT-mlir.md``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

MLIR_DIR = Path(__file__).resolve().parent.parent / "data" / "mlir"
MAGIC = b"ML\xefR"


def mlir_fixture(name: str) -> bytes:
    """A committed fixture by file name (``func.v6.mlirbc``)."""
    return (MLIR_DIR / name).read_bytes()


def mlir_fixtures() -> list[str]:
    return sorted(p.name for p in MLIR_DIR.glob("*.mlirbc"))


@lru_cache(maxsize=1)
def mlir_oracle() -> Dict[str, Any]:
    return json.loads((MLIR_DIR / "oracle.json").read_text())


# ----- writer -----


def varint(value: int) -> bytes:
    """PrefixVarInt: the trailing zero bits of the first byte give the extra byte count."""
    if value < 0 or value >= 1 << 64:
        raise ValueError(value)
    for extra in range(8):
        bits = 7 * (extra + 1)
        if value < 1 << bits:
            encoded = ((value << 1) | 1) << extra
            return encoded.to_bytes(extra + 1, "little")
    return b"\x00" + value.to_bytes(8, "little")


def header(version: int = 6, producer: bytes = b"test") -> bytes:
    return MAGIC + varint(version) + producer + b"\x00"


def section(sid: int, payload: bytes, align: Optional[int] = None, pad: int = 0, fill: int = 0xCB,
            length: Optional[int] = None) -> bytes:
    """One section: id byte (0x80 = aligned), varint length, [varint alignment, padding], payload."""
    out = bytes([sid | (0x80 if align is not None else 0)]) + varint(len(payload) if length is None else length)
    if align is not None:
        out += varint(align) + bytes([fill]) * pad
    return out + payload


def file_of(sections: Iterable[Tuple[int, bytes]], version: int = 6) -> bytes:
    return header(version) + b"".join(section(sid, payload) for sid, payload in sections)
