"""DOT tokens over a window of the file.

``Need`` means the window ends before the next token can be known. No valid graph ends inside a name or a
number (it closes with ``}``), so a name touching the window end always asks for more.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import thirdparty.pparse.lib as pparse

_TRIVIA = re.compile(rb"(?:\s+|//[^\n]*\n|/\*.*?\*/|#[^\n]*\n)*", re.DOTALL)
_QUOTED = re.compile(rb'"((?:[^"\\]|\\.)*)"', re.DOTALL)
_PUNCTUATION = re.compile(rb"->|--|[{}\[\];,=:+]")
_NAME = re.compile(rb"[A-Za-z_\x80-\xff][A-Za-z_0-9\x80-\xff]*|-?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)")
_ESCAPES = re.compile(r'\\(\r?\n|")')


class Need(Exception):
    """The next token is not complete in this window."""


class Tokens:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0
        self._next: Optional[Tuple[str, str, int]] = None

    def _scan(self) -> Tuple[str, str, int]:
        data = self.data
        at = _TRIVIA.match(data, self.at).end()
        if at >= len(data) or data[at : at + 2] in (b"/*", b"//") or data[at : at + 1] == b"#":
            raise Need
        first = data[at : at + 1]
        if first == b'"':
            found = _QUOTED.match(data, at)
            if not found:
                raise Need
            text = found[1].decode("utf-8", "replace")
            return "string", _ESCAPES.sub(lambda m: '"' if m[1] == '"' else "", text), found.end()
        if first == b"<":
            depth = 0
            for index in range(at, len(data)):
                depth += {0x3C: 1, 0x3E: -1}.get(data[index], 0)
                if not depth:
                    return "html", data[at : index + 1].decode("utf-8", "replace"), index + 1
            raise Need
        if first == b"-" and at + 1 >= len(data):
            raise Need
        found = _PUNCTUATION.match(data, at)
        if found:
            return "punct", found[0].decode(), found.end()
        found = _NAME.match(data, at)
        if not found:
            if first in (b"-", b".", b"/"):
                if len(data) - at < 3:
                    raise Need
            raise pparse.UnsupportedFormatException(f"unexpected byte {first!r} in DOT text")
        if found.end() >= len(data):
            raise Need
        return "name", found[0].decode("utf-8", "replace"), found.end()

    def peek(self) -> Tuple[str, str]:
        if self._next is None:
            self._next = self._scan()
        return self._next[0], self._next[1]

    def take(self) -> Tuple[str, str]:
        kind, text = self.peek()
        self.at = self._next[2]  # type: ignore[index]
        self._next = None
        return kind, text

    def punct(self, *expected: str) -> Optional[str]:
        """Consume and return the next token if it is one of ``expected``."""
        kind, text = self.peek()
        if kind == "punct" and text in expected:
            self.take()
            return text
        return None

    def expect(self, expected: str) -> None:
        if not self.punct(expected):
            raise pparse.UnsupportedFormatException(f"expected {expected!r} in DOT text, found {self.peek()[1]!r}")

    def keyword(self) -> Optional[str]:
        kind, text = self.peek()
        return text.lower() if kind == "name" else None

    def identifier(self) -> str:
        """An ID; quoted strings may be joined with ``+``."""
        kind, text = self.take()
        if kind == "punct":
            raise pparse.UnsupportedFormatException(f"expected a DOT ID, found {text!r}")
        parts: List[str] = [text]
        while kind == "string" and self.punct("+"):
            kind, text = self.take()
            if kind != "string":
                raise pparse.UnsupportedFormatException("only quoted DOT strings can be joined")
            parts.append(text)
        return "".join(parts)
