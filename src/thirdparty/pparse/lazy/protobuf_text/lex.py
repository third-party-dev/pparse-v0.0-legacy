"""Lexical rules for schema-free protobuf text format."""

from __future__ import annotations

import codecs
import io
import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.memory import admit

BOM = b"\xef\xbb\xbf"
WHITESPACE = b" \t\n\r\v\f"
CHUNK = 4096

IDENT = rb"[A-Za-z_][A-Za-z_0-9]*"
IDENTIFIER = re.compile(IDENT)
DECIMAL = rb"(?:0|[1-9][0-9]*)"
EXPONENT = rb"[eE][+-]?[0-9]+"
INTEGER = re.compile(rb"(?:0[xX][0-9a-fA-F]+|0[0-7]+|" + DECIMAL + rb")")
FLOAT = re.compile(
    rb"(?:(?:(?:\.[0-9]+|"
    + DECIMAL
    + rb"\.[0-9]*)(?:"
    + EXPONENT
    + rb")?|"
    + DECIMAL
    + EXPONENT
    + rb")[fF]?|"
    + DECIMAL
    + rb"[fF])"
)
NUMERIC_PREFIX = re.compile(rb"(?:0[xX]|\.|(?:\.[0-9]+|" + DECIMAL + rb"(?:\.[0-9]*)?)[eE][+-]?)")
ATOM = re.compile(rb"[A-Za-z0-9_.+-]+")
TYPE_NAME = re.compile(IDENT + rb"(?:\." + IDENT + rb")*")
URL_PREFIX = re.compile(
    rb"(?:[A-Za-z0-9_.~!$&'()*+,;=\-]|%[0-9a-fA-F]{2})(?:[A-Za-z0-9_./~!$&'()*+,;=\-]|%[0-9a-fA-F]{2})*"
)
QUOTED_RUN = {
    b"'": re.compile(rb"(?:[^'\\\n\x00]|\\[^\n\x00])+"),
    b'"': re.compile(rb'(?:[^"\\\n\x00]|\\[^\n\x00])+'),
}
ESCAPE = re.compile(rb"\\(?:[0-7]{1,3}|[xX][0-9a-fA-F]{1,2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.)")
ESCAPED = dict(zip(b"abfnrtv?\\'\"", b"\a\b\f\n\r\t\v?\\'\""))


def invalid(offset: int, why: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(f"Invalid protobuf text at byte {offset}: {why}", offset=offset)


def short(reader: pparse.Reader, what: str) -> pparse.EndOfDataException:
    position = reader.tell()
    return pparse.EndOfDataException(
        f"Not enough data for protobuf text {what} at byte {position}", offset=position, needed=1, available=0
    )


def at_end(reader: pparse.Reader) -> bool:
    """A zero-byte peek may also mean bytes of a declared range have yet to arrive."""
    if isinstance(reader, pparse.Range):
        length = reader.final_length()
        return length is not None and reader.tell() >= reader.start() + length
    data = reader.data()
    length = data.length
    return length is not None and reader.tell() >= length and getattr(data, "complete", True)


def trivia(reader: pparse.Reader) -> bytes:
    """Skip ASCII whitespace and whole # comments on a lookahead reader."""
    while True:
        first = bytes(reader.peek(1))
        if not first:
            return b""
        if first in WHITESPACE:
            chunk = bytes(reader.peek(CHUNK))
            reader.skip(len(chunk) - len(chunk.lstrip(WHITESPACE)))
        elif first == b"#":
            _comment(reader)
        else:
            return first


def _comment(reader: pparse.Reader) -> None:
    decoder = codecs.getincrementaldecoder("utf-8")()
    while True:
        chunk = bytes(reader.peek(CHUNK))
        buffered = len(decoder.getstate()[0])
        if not chunk:
            if buffered:
                raise short(reader, "UTF-8 character in comment")
            return
        newline = chunk.find(b"\n")
        text = chunk if newline == -1 else chunk[: newline + 1]
        nul = text.find(b"\0")
        if nul >= 0:
            raise invalid(reader.tell() + nul, "NUL in comment")
        try:
            decoder.decode(text, final=newline >= 0)
        except UnicodeDecodeError as error:
            raise invalid(reader.tell() - buffered + error.start, "invalid UTF-8 in comment") from None
        reader.skip(len(text))
        if newline >= 0:
            return


def run(reader: pparse.Reader, pattern: re.Pattern[bytes]) -> tuple[bytes, bool]:
    """Read a lexical run across windows. Return the bytes and whether it reached available EOF."""
    parts = []
    size = 0
    budget = 1 << 20
    while True:
        chunk = bytes(reader.peek(CHUNK))
        if not chunk:
            return b"".join(parts), True
        match = pattern.match(chunk)
        if match is None:
            return b"".join(parts), False
        length = match.end()
        size += length
        if size >= budget:
            admit(size, "protobuf text token")
            budget *= 2
        parts.append(match[0])
        reader.skip(length)
        if length < len(chunk):
            return b"".join(parts), False


def scalar(reader: pparse.Reader, *, root: bool) -> tuple[str, str]:
    """Read an identifier or number with an optional syntactic minus sign."""
    start = reader.tell()
    negative = bytes(reader.peek(1)) == b"-"
    if negative:
        reader.skip(1)
        if not trivia(reader):
            raise short(reader, "value after minus")
    atom, exhausted = run(reader, ATOM)
    if IDENTIFIER.fullmatch(atom):
        kind = "identifier"
    elif INTEGER.fullmatch(atom):
        kind = "integer"
    elif FLOAT.fullmatch(atom):
        kind = "float"
    elif exhausted and NUMERIC_PREFIX.fullmatch(atom):
        raise short(reader, "scalar token")
    else:
        raise invalid(start, "expected an identifier, number, or string")
    if exhausted and (not root or not at_end(reader)):
        raise short(reader, "scalar token")
    return kind, ("-" if negative else "") + atom.decode("ascii")


def name(reader: pparse.Reader) -> str:
    """Read an ordinary name, extension name, or expanded Any type URL."""
    start = reader.tell()
    if bytes(reader.peek(1)) != b"[":
        atom, exhausted = run(reader, ATOM)
        if not IDENTIFIER.fullmatch(atom):
            raise invalid(start, "expected a field name")
        if exhausted:
            raise short(reader, "field name and value")
        return atom.decode("ascii")

    reader.skip(1)
    parts = []
    while True:
        first = trivia(reader)
        if first == b"]":
            reader.skip(1)
            break
        if not first:
            raise short(reader, "closing bracket of a field name")
        # A percent escape may cross a read window, so gather raw name bytes first.
        part, exhausted = run(reader, BRACKET_WORD)
        if exhausted:
            raise short(reader, "closing bracket of a field name")
        if not part:
            raise invalid(reader.tell(), "invalid byte in bracketed field name")
        parts.append(part)
    full = b"".join(parts)
    prefix, slash, suffix = full.rpartition(b"/")
    if not TYPE_NAME.fullmatch(suffix) or (slash and not URL_PREFIX.fullmatch(prefix)):
        raise invalid(start, "invalid qualified field name")
    return "[" + full.decode("ascii") + "]"


# A run inside brackets ends only at trivia or at the closing bracket.
BRACKET_WORD = re.compile(rb"[^\x00\x09-\x0d \]#]+")


def _decode(raw: bytes, start: int) -> bytes:
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise invalid(start + error.start, "invalid UTF-8 in quoted string") from None

    def replace(match: re.Match[bytes]) -> bytes:
        code = match[0][1:]
        first = code[0]
        if first in ESCAPED:
            return bytes((ESCAPED[first],))
        try:
            if ord("0") <= first <= ord("7"):
                return bytes((int(code, 8),))
            if len(code) > 1 and first in b"xX":
                return bytes((int(code[1:], 16),))
            if len(code) in (5, 9) and first in b"uU":
                return chr(int(code[1:], 16)).encode("utf-8")
        except ValueError:
            pass
        raise invalid(start + match.start(), "invalid quoted string escape")

    admit(len(raw), "protobuf text quoted string")
    return ESCAPE.sub(replace, raw)


def quoted(reader: pparse.Reader) -> bytes:
    """Read one quoted fragment. Its escaped output may contain arbitrary bytes."""
    quote = bytes(reader.peek(1))
    reader.skip(1)
    start = reader.tell()
    parts = []
    size = 0
    budget = 1 << 20
    while True:
        segment, exhausted = run(reader, QUOTED_RUN[quote])
        if exhausted:
            raise short(reader, "closing quote")
        parts.append(segment)
        size += len(segment)
        if size >= budget:
            admit(size, "protobuf text quoted string")
            budget = max(budget * 2, size * 2)
        char = bytes(reader.peek(1))
        if char == quote:
            reader.skip(1)
            return _decode(b"".join(parts), start)
        if char != b"\\":
            raise invalid(reader.tell(), "newline or NUL in quoted string")
        pair = bytes(reader.peek(2))
        if len(pair) < 2:
            raise short(reader, "quoted string escape")
        if pair[1] in b"\n\0":
            raise invalid(reader.tell() + 1, "newline or NUL in quoted string")
        parts.append(pair)
        size += 2
        reader.skip(2)


def _field_prefix(reader: pparse.Reader, *, require_colon: bool = False) -> bytes:
    if not trivia(reader):
        return b""
    name(reader)
    first = trivia(reader)
    if first == b":":
        reader.skip(1)
        first = trivia(reader)
        allowed = b"{<['\"-._ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    else:
        allowed = b"" if require_colon else b"{<["
    return first if first and first in allowed else b""


def probe_text(head: bytes, named: bool) -> bool:
    """Check a bounded text sample. Outside known suffixes, require a nested field."""
    reader = pparse.BytesIoData(io.BytesIO(head)).open()
    if head.startswith(BOM):
        reader.skip(len(BOM))
    try:
        first = _field_prefix(reader)
        if named:
            return bool(first)
        if first in (b"{", b"<"):
            reader.skip(1)
            return bool(_field_prefix(reader, require_colon=True))
        return False
    except (pparse.EndOfDataException, pparse.UnsupportedFormatException):
        return False
