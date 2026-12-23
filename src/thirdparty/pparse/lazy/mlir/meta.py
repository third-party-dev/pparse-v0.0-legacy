"""MLIR bytecode constants, the PrefixVarInt codec and dialect code tables.

Every layout here is described, with its evidence level, in
``docs/formats/FORMAT-mlir.md``. Names follow LLVM (``BytecodeReader.cpp``) as
quoted by Netron ``source/mlir.js``; each table entry marked as seen was decoded
on a sample in ``tests/labs/mlir``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

MAGIC = b"ML\xefR"  # FORMAT §Identification, E5
MAX_VERSION = 6  # newest bytecode version with a known layout (FORMAT §Versions)
MAX_PRODUCER = 1024  # producer strings seen: 13-17 bytes; longer is not MLIR bytecode
MAX_SECTION = 1 << 40  # larger section lengths are treated as damage, not truncation
PAD_BYTE = 0xCB  # section and blob alignment fill (FORMAT §Primitive encodings, E3/E2)
MAX_ALIGNMENT = 1 << 16  # larger alignments are treated as hostile
MAX_ASM_TEXT = 4096  # textual attr/type entries longer than this keep only a prefix
ENTRY_BATCH = 256  # attr/type entries decoded per state step

SECTION_NAMES = {
    0: "string",
    1: "dialect",
    2: "attr_type",
    3: "attr_type_offset",
    4: "ir",
    5: "resource",
    6: "resource_offset",
    7: "dialect_version",
    8: "properties",
}
NUM_SECTIONS = 9
STRING, DIALECT, ATTR_TYPE, ATTR_TYPE_OFFSET, IR, RESOURCE, RESOURCE_OFFSET, DIALECT_VERSION, PROPERTIES = range(9)

# Bytecode version features (FORMAT §Versions, all confirmed on v0-v6 twins).
V_DIALECT_VERSIONING = 1
V_LAZY_LOADING = 2
V_USE_LIST_ORDERING = 3
V_ELIDE_BLOCK_ARG_LOC = 4
V_NATIVE_PROPERTIES = 5

# Op encoding mask bits (FORMAT §IR section, E4).
OP_HAS_ATTRS = 0x01
OP_HAS_RESULTS = 0x02
OP_HAS_OPERANDS = 0x04
OP_HAS_SUCCESSORS = 0x08
OP_HAS_REGIONS = 0x10
OP_HAS_USE_LIST_ORDERS = 0x20
OP_HAS_PROPERTIES = 0x40

RESOURCE_KINDS = {0: "blob", 1: "bool", 2: "string"}


class Short(ValueError):
    """The buffer ends inside a value."""


def decode_varint(buf: bytes, pos: int, end: Optional[int] = None) -> Tuple[int, int]:
    """Decode one PrefixVarInt at ``buf[pos]``; return ``(value, next_pos)``.

    Not LEB128: the number of trailing zero bits of the first byte gives the
    length (FORMAT §Primitive encodings, E5).
    """
    end = len(buf) if end is None else end
    if pos >= end:
        raise Short("varint")
    first = buf[pos]
    if first & 1:
        return first >> 1, pos + 1
    if first == 0:
        if pos + 9 > end:
            raise Short("varint")
        return int.from_bytes(buf[pos + 1:pos + 9], "little"), pos + 9
    n = (first & -first).bit_length()  # trailing zeros + 1 = total bytes
    if pos + n > end:
        raise Short("varint")
    return int.from_bytes(buf[pos:pos + n], "little") >> n, pos + n


def decode_svarint(buf: bytes, pos: int, end: Optional[int] = None) -> Tuple[int, int]:
    value, pos = decode_varint(buf, pos, end)
    return (value >> 1) ^ -(value & 1), pos


def varint_length(first: int) -> int:
    """Total length of a PrefixVarInt from its first byte."""
    if first & 1:
        return 1
    if first == 0:
        return 9
    return (first & -first).bit_length()


class Cursor:
    """Read PrefixVarInts and bytes from an in-memory buffer."""

    def __init__(self, buf: bytes, pos: int = 0, end: Optional[int] = None) -> None:
        self.buf = buf
        self.pos = pos
        self.end = len(buf) if end is None else end

    def left(self) -> int:
        return self.end - self.pos

    def varint(self) -> int:
        value, pos = decode_varint(self.buf, self.pos, min(self.end, len(self.buf)))
        self.pos = pos
        return value

    def svarint(self) -> int:
        value, pos = decode_svarint(self.buf, self.pos, min(self.end, len(self.buf)))
        self.pos = pos
        return value

    def flagged(self) -> Tuple[int, bool]:
        value = self.varint()
        return value >> 1, bool(value & 1)

    def byte(self) -> int:
        if self.pos >= min(self.end, len(self.buf)):
            raise Short("byte")
        self.pos += 1
        return self.buf[self.pos - 1]

    def take(self, n: int) -> bytes:
        """Move past ``n`` bytes; the slice is short when the buffer is only a head of the entry."""
        if n < 0 or n > self.left():
            raise Short("bytes")
        self.pos += n
        return self.buf[self.pos - n:self.pos]

    def count(self, minimum: int = 1) -> int:
        """A count of records of at least ``minimum`` bytes each, checked against what is left."""
        n = self.varint()
        if n * minimum > self.left():
            raise ValueError(f"count {n} exceeds the {self.left()} bytes left")
        return n


# ----- builtin dialect (FORMAT §Attr/type section tables, Netron l.19702-19997) -----

BUILTIN_SCALAR_TYPES = {
    1: "index", 3: "bf16", 4: "f16", 5: "f32", 6: "f64", 7: "f80", 8: "f128", 12: "none",
    21: "tf32", 22: "f8E5M2", 23: "f8E4M3", 24: "f8E4M3FN", 25: "f8E5M2FNUZ", 26: "f8E4M3FNUZ",
    27: "f8E4M3B11FNUZ", 28: "f8E3M4", 29: "f4E2M1FN", 30: "f6E2M3FN", 31: "f6E3M2FN", 32: "f8E8M0FNU",
    33: "token",
}

BUILTIN_ATTR_NAMES = {
    0: "array", 1: "dictionary", 2: "string", 3: "string_typed", 4: "flat_symbol_ref", 5: "symbol_ref",
    6: "type", 7: "unit", 8: "integer", 9: "float", 10: "callsite_loc", 11: "file_line_col_loc",
    12: "fused_loc", 13: "fused_loc_metadata", 14: "name_loc", 15: "unknown_loc",
    16: "dense_resource", 17: "dense_array", 18: "dense", 19: "dense_string", 20: "sparse",
    21: "distinct", 22: "file_line_col_range",
}

DENSE_ATTRS = {"dense", "dense_array", "dense_resource", "dense_string", "vhlo_tensor"}


def _refs(c: Cursor) -> List[int]:
    return [c.varint() for _ in range(c.count())]


def _shape(c: Cursor) -> List[int]:
    return [c.svarint() for _ in range(c.count())]


def decode_builtin_type(c: Cursor) -> Dict[str, Any]:
    code = c.varint()
    out: Dict[str, Any] = {"code": code}
    if code in BUILTIN_SCALAR_TYPES:
        out.update(kind="scalar", scalar=BUILTIN_SCALAR_TYPES[code])
    elif code == 0:
        packed = c.varint()
        width, sign = packed >> 2, packed & 3
        out.update(kind="scalar", scalar=("i", "si", "ui", "ui")[sign] + str(width))
    elif code == 2:
        out.update(kind="function", inputs=_refs(c), results=_refs(c))
    elif code == 9:
        out.update(kind="complex", element=c.varint())
    elif code in (10, 11):
        if code == 11:
            out["memory_space"] = c.varint()
        out.update(kind="memref", shape=_shape(c), element=c.varint(), layout=c.varint())
    elif code in (13, 14, 19, 20):
        if code == 14:
            out["encoding"] = c.varint()
        if code == 20:
            out["scalable"] = list(c.take(c.count()))
        out.update(kind="vector" if code in (19, 20) else "tensor", shape=_shape(c), element=c.varint())
    elif code == 15:
        out.update(kind="tuple", types=_refs(c))
    elif code in (16, 17):
        if code == 17:
            out["memory_space"] = c.varint()
        out.update(kind="unranked_memref", element=c.varint())
    elif code == 18:
        out.update(kind="unranked_tensor", element=c.varint())
    else:
        raise ValueError(f"unknown builtin type code {code}")
    return out


def int_width(scalar: Optional[str]) -> Optional[int]:
    """Bit width of an integer or index scalar type name."""
    if scalar == "index":
        return 64
    m = re.fullmatch(r"[su]?i(\d+)", scalar or "")
    return int(m.group(1)) if m else None


FLOAT_WIDTHS = {
    "f16": 16, "bf16": 16, "f32": 32, "f64": 64, "f80": 80, "f128": 128, "tf32": 19, "f4E2M1FN": 4,
    "f6E2M3FN": 6, "f6E3M2FN": 6,
}


def float_width(scalar: Optional[str]) -> Optional[int]:
    if scalar is None:
        return None
    if scalar.startswith("f8"):
        return 8
    return FLOAT_WIDTHS.get(scalar)


def _apint(c: Cursor, width: int) -> Any:
    """APInt as written by the bytecode writer: a byte, a signed varint or 64-bit words."""
    if width <= 8:
        return c.byte()
    if width <= 64:
        return c.svarint()
    words = [c.svarint() & ((1 << 64) - 1) for _ in range(c.count())]
    return sum(w << (64 * i) for i, w in enumerate(words))


def decode_builtin_attr(c: Cursor, base: int, scalar_of: Any) -> Dict[str, Any]:
    """Decode one builtin attribute. ``base`` maps cursor positions to extraction offsets.

    ``scalar_of(type_index)`` returns the scalar type name of a type entry (or None).
    """
    code = c.varint()
    name = BUILTIN_ATTR_NAMES.get(code)
    if name is None:
        raise ValueError(f"unknown builtin attribute code {code}")
    out: Dict[str, Any] = {"code": code, "kind": name}
    if code == 0:
        out["elements"] = _refs(c)
    elif code == 1:
        n = c.count(2)
        out["items"] = [[c.varint(), c.varint()] for _ in range(n)]
    elif code in (2, 4):
        out["string"] = c.varint()
    elif code == 3:
        out.update(string=c.varint(), type=c.varint())
    elif code == 5:
        out.update(string=c.varint(), nested=_refs(c))
    elif code == 6:
        out["type"] = c.varint()
    elif code in (8, 9):
        out["type"] = c.varint()
        scalar = scalar_of(out["type"])
        width = int_width(scalar) if code == 8 else float_width(scalar)
        if width is None:
            raise ValueError(f"unknown width for {scalar!r}")
        out["bits" if code == 9 else "value"] = _apint(c, width)
    elif code == 10:
        out.update(callee=c.varint(), caller=c.varint())
    elif code == 11:
        out.update(filename=c.varint(), line=c.varint(), column=c.varint())
    elif code in (12, 13):
        out["locations"] = _refs(c)
        if code == 13:
            out["metadata"] = c.varint()
    elif code == 14:
        out.update(name=c.varint(), child=c.varint())
    elif code == 16:
        out.update(type=c.varint(), handle=c.varint())
    elif code in (17, 18):
        out["type"] = c.varint()
        if code == 17:
            out["count"] = c.varint()
        length = c.varint()
        out.update(blob_offset=base + c.pos, blob_len=length)
        c.take(length)
    elif code == 19:
        out.update(type=c.varint(), splat=bool(c.varint()))
        values = []
        while c.left():
            values.append(c.varint())
        out["strings"] = values
    elif code == 20:
        out.update(type=c.varint(), indices=c.varint(), values=c.varint())
    elif code == 21:
        out["referenced"] = c.varint()
    elif code == 22:
        out.update(filename=c.varint(), positions=_refs(c))
    return out


# ----- VHLO (StableHLO portable artifacts; FORMAT §VHLO, E2) -----

VHLO_SCALAR_TYPES = {
    0: "i1", 2: "bf16", 3: "f16", 4: "f32", 5: "f64", 6: "f8E4M3FN", 7: "f8E5M2", 9: "index",
    10: "i4", 11: "i8", 12: "i16", 13: "i32", 14: "i64", 15: "ui4", 16: "ui8", 17: "ui16", 18: "ui32",
    19: "ui64", 22: "token", 27: "f8E4M3FNUZ", 28: "f8E5M2FNUZ", 29: "f8E4M3B11FNUZ", 31: "i2", 32: "ui2",
    33: "none", 34: "tf32", 35: "f8E4M3", 36: "f8E3M4", 37: "f4E2M1FN", 38: "f6E2M3FN", 39: "f6E3M2FN",
    40: "f8E8M0FNU",
}


def decode_vhlo_type(c: Cursor) -> Dict[str, Any]:
    code = c.varint()
    out: Dict[str, Any] = {"code": code}
    if code in VHLO_SCALAR_TYPES:
        out.update(kind="scalar", scalar=VHLO_SCALAR_TYPES[code])
    elif code == 1:
        out.update(kind="complex", element=c.varint())
    elif code == 8:
        out.update(kind="function", inputs=_refs(c), results=_refs(c))
    elif code in (20, 21):
        if code == 21:
            out["encoding"] = c.varint()
        out.update(kind="tensor", shape=_shape(c), element=c.varint())
    elif code == 25:
        out.update(kind="unranked_tensor", element=c.varint())
    else:
        raise ValueError(f"vhlo type code {code} not decoded")
    return out


def decode_vhlo_attr(c: Cursor, base: int) -> Dict[str, Any]:
    code = c.varint()
    if code != 15:
        raise ValueError(f"vhlo attribute code {code} not decoded")
    out: Dict[str, Any] = {"code": code, "kind": "vhlo_tensor", "type": c.varint()}
    length = c.varint()
    out.update(blob_offset=base + c.pos, blob_len=length)
    c.take(length)
    return out


# ----- tensor storage (FORMAT §Tensors, E2/E3) -----

REGISTRY_DTYPES = {
    "i1": "BOOL", "i8": "I8", "si8": "I8", "ui8": "U8", "i16": "I16", "si16": "I16", "ui16": "U16",
    "i32": "I32", "si32": "I32", "ui32": "U32", "i64": "I64", "si64": "I64", "ui64": "U64", "index": "I64",
    "f16": "F16", "bf16": "BF16", "f32": "F32", "f64": "F64", "f8E4M3FN": "F8_E4M3", "f8E5M2": "F8_E5M2",
    "complex<f32>": "C64", "complex<f64>": "C128",
}


def element_bytes(scalar: Optional[str]) -> Optional[int]:
    """Bytes per element in dense storage, or None when no rule is confirmed.

    Integers take ceil(bits/8) bytes (i4 confirmed), index 8; f16/bf16/f32/f64
    and the 8-bit floats take their width. i1 is bit-packed (handled apart).
    f80/f128/tf32/f4/f6 have no confirmed rule.
    """
    if scalar is None:
        return None
    factor = 1  # complex<complex<...>> doubles per level; unwrapped in a loop, the text comes from the file
    while scalar.startswith("complex<") and scalar.endswith(">"):
        scalar, factor = scalar[8:-1], factor * 2
    if factor > 1:
        inner = element_bytes(scalar)
        return None if inner is None else factor * inner
    width = int_width(scalar)
    if width is not None:
        return (width + 7) // 8
    width = {"f16": 16, "bf16": 16, "f32": 32, "f64": 64}.get(scalar)
    if width is None and scalar.startswith("f8E"):
        width = 8
    return None if width is None else width // 8


def dense_layout(scalar: Optional[str], shape: Optional[List[int]], blob_len: int) -> Dict[str, Any]:
    """Element count, expected bytes, splat and packing of a dense blob."""
    out: Dict[str, Any] = {"elem_count": None, "nbytes": None, "splat": False, "packing": None, "status": "unknown"}
    if shape is None or any(d < 0 for d in shape):
        out["status"] = "dynamic or unknown shape"
        return out
    count = 1
    for d in shape:
        count *= d
    out["elem_count"] = count
    if scalar == "i1":
        out["packing"] = "bits_lsb"
        packed = (count + 7) // 8
        if blob_len == packed:
            out.update(nbytes=packed, status="ok")
        elif blob_len == 1 and count > 1:
            out.update(nbytes=1, splat=True, status="ok")
        else:
            out.update(nbytes=packed, status="length mismatch")
        return out
    size = element_bytes(scalar)
    if size is None:
        out["status"] = f"no storage rule for {scalar}"
        return out
    if blob_len == count * size:
        out.update(nbytes=blob_len, status="ok")
    elif blob_len == size and count > 1:
        out.update(nbytes=size, splat=True, status="ok")
    else:
        out.update(nbytes=count * size, status="length mismatch")
    return out


# IREE external parameters, written as textual attribute entries (FORMAT §Tensors, E3).
IREE_PARAMETER = re.compile(
    r'#stream\.parameter\.named<"((?:[^"\\]|\\.)*)"::"((?:[^"\\]|\\.)*)"[^>]*>\s*:\s*tensor<([^>]*)>'
)


def parse_tensor_text(text: str) -> Tuple[Optional[List[int]], Optional[str]]:
    """``"1536x16xf16"`` -> ``([1536, 16], "f16")``; dynamic dims become -1."""
    parts = text.strip().split("x")
    shape: List[int] = []
    for part in parts[:-1]:
        part = part.strip()
        if part == "?":
            shape.append(-1)
        elif part.isdigit():
            shape.append(int(part))
        else:
            return None, None
    return shape, parts[-1].strip() or None


# Text form (FORMAT §Identification, E1-E2), after Netron's sniffing regexes.
TEXT_SIGNALS = [
    re.compile(p)
    for p in (
        r"^\s*module\s*(@[\w$.-]+\s*)?(attributes\s*)?\{",
        r"\bfunc\.func\b.*@",
        r'%[\w.$-]+\s*=\s*"[\w.]+"\s*\(',
        r"%[\w.$-]+\s*=\s*[a-z_]+\.[\w.]+[\s(]",
        r"^\s*#[\w.$-]+\s*=\s*loc\s*\(",
        r"^\s*[!#][\w.$-]+\s*=\s*[!#][\w.]+<",
    )
]
TEXT_EXTENSIONS = (".mlir", ".mlir.txt")
