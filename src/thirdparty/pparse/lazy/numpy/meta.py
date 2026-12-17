"""NPY prefix, bounded header literals and dtype sizes (FORMAT-numpy.md)."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from math import prod
from typing import NamedTuple

MAGIC = b"\x93NUMPY"
VERSIONS = {(1, 0): (2, "latin1"), (2, 0): (4, "latin1"), (3, 0): (4, "utf-8")}
MAX_HEADER_SIZE = 1 << 20
MAX_DIRECTORY_SIZE = 1 << 16
MAX_DEPTH = 32
MAX_OFFSET = (1 << 63) - 1
INTEGER = re.compile(r"[0-9]{1,19}")
TYPESTR = re.compile(r"([<>=|])([biufcmMOSUV])([0-9]{0,19})(\[[A-Za-z0-9]+\])?")
CANONICAL_TYPES = {
    "b1": "BOOL",
    "i1": "I8",
    "i2": "I16",
    "i4": "I32",
    "i8": "I64",
    "u1": "U8",
    "u2": "U16",
    "u4": "U32",
    "u8": "U64",
    "f2": "F16",
    "f4": "F32",
    "f8": "F64",
    "c8": "C64",
    "c16": "C128",
}


class HeaderLiteral:
    """Read only the literal types emitted by NumPy's header writer."""

    def __init__(self, text: str, legacy: bool) -> None:
        self.tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        self.legacy = legacy
        self.current = next(self.tokens)

    def take(self, text: str) -> bool:
        if self.current.string != text:
            return False
        self.current = next(self.tokens)
        return True

    def expect(self, text: str) -> None:
        if not self.take(text):
            raise ValueError(f"expected {text!r}")

    def string(self) -> str:
        if self.current.type != tokenize.STRING:
            raise ValueError("expected a quoted string")
        # Evaluate one string token only. No compound expression reaches Python's AST parser.
        value = ast.literal_eval(self.current.string)
        if not isinstance(value, str):
            raise ValueError("expected a text string")
        self.current = next(self.tokens)
        return value

    def value(self, depth: int):
        if depth > MAX_DEPTH:
            raise ValueError("literal nesting exceeds limit")
        token = self.current
        if token.type == tokenize.STRING:
            return self.string()
        if self.take("None"):
            return None
        if token.string in ("True", "False"):
            self.take(token.string)
            return token.string == "True"
        if token.type == tokenize.NUMBER and INTEGER.fullmatch(token.string):
            self.take(token.string)
            # Python 2 repr appends L to long integers, without intervening whitespace.
            if self.legacy and self.current.string == "L" and self.current.start == token.end:
                self.take("L")
            return int(token.string)
        if token.string in ("[", "("):
            self.take(token.string)
            close = "]" if token.string == "[" else ")"
            items = []
            if self.take(close):
                return items if close == "]" else ()
            items.append(self.value(depth + 1))
            if close == ")" and self.take(close):
                raise ValueError("singleton tuple needs a comma")
            while not self.take(close):
                self.expect(",")
                if self.take(close):
                    break
                items.append(self.value(depth + 1))
            return items if close == "]" else tuple(items)
        raise ValueError("invalid header literal")

    def mapping(self) -> dict:
        out = {}
        self.expect("{")
        while not self.take("}"):
            key = self.string()
            if key in out or key not in ("descr", "fortran_order", "shape"):
                raise ValueError("unexpected or duplicate header key")
            self.expect(":")
            out[key] = self.value(0)
            if self.take("}"):
                break
            self.expect(",")
        if self.current.type == tokenize.NEWLINE:
            self.current = next(self.tokens)
        if len(out) != 3 or self.current.type != tokenize.ENDMARKER:
            raise ValueError("expected exactly descr, fortran_order and shape")
        return out


def array_shape(value) -> tuple:
    if (
        not isinstance(value, tuple)
        or len(value) > 64
        or any(type(dim) is not int or not 0 <= dim <= MAX_OFFSET for dim in value)
    ):
        raise ValueError("invalid array shape")
    return value


def parse_header(raw: bytes, version: tuple) -> tuple[dict, int]:
    if not raw.endswith(b"\n"):
        raise ValueError("header does not end in a newline")
    body = raw[:-1].rstrip(b" ")
    try:
        header = HeaderLiteral(body.decode(VERSIONS[version][1]).lstrip(" "), version < (3, 0)).mapping()
        array_shape(header["shape"])
        if type(header["fortran_order"]) is not bool:
            raise ValueError("invalid fortran_order")
    except (SyntaxError, tokenize.TokenError, StopIteration) as exc:
        raise ValueError("invalid header literal") from exc
    return header, len(raw) - len(body) - 1


class DtypeLayout(NamedTuple):
    type: str
    itemsize: int | None
    hasobject: bool


def dtype_layout(descr) -> DtypeLayout:
    if isinstance(descr, str):
        match = TYPESTR.fullmatch(descr)
        if match is None:
            return DtypeLayout(descr, None, False)
        _, kind, width, unit = match.groups()
        if kind == "O" and unit is None:
            return DtypeLayout("OBJECT", None, True)
        if not width or (unit is not None and kind not in "mM"):
            return DtypeLayout(descr, None, False)
        size = int(width)
        if kind == "U":
            size *= 4
        if size > MAX_OFFSET:
            raise ValueError("dtype item size exceeds format reader limit")
        return DtypeLayout(CANONICAL_TYPES.get(kind + width, descr), size, False)

    if isinstance(descr, list):
        size = 0
        known = True
        objects = False
        for field in descr:
            if not isinstance(field, tuple) or len(field) not in (2, 3):
                raise ValueError("invalid structured dtype field")
            name = field[0]
            if not isinstance(name, str) and not (
                isinstance(name, tuple) and len(name) == 2 and isinstance(name[1], str)
            ):
                raise ValueError("invalid structured dtype field name")
            layout = dtype_layout(field[1])
            count = prod(array_shape(field[2])) if len(field) == 3 else 1
            objects |= layout.hasobject
            if layout.itemsize is None:
                known = False
            else:
                size += count * layout.itemsize
                if size > MAX_OFFSET:
                    raise ValueError("structured dtype size exceeds format reader limit")
        return DtypeLayout("STRUCT", size if known else None, objects)

    raise ValueError("invalid dtype descriptor")
