"""Tokenizer and flat NNEF 1.0 statement grammar."""

import re

import thirdparty.pparse.lib as pparse

TRIVIA = rb"(?:[ \t\r\n]|\#[^\r\n]*(?:\r\n?|\n|$))*"
VERSION = re.compile(TRIVIA + rb"version\s+([0-9]+\.[0-9]+)\s*;")
GRAPH = re.compile(rb"\bgraph\s+[a-zA-Z_]\w*\s*\(")
QUANT = re.compile(TRIVIA + rb"""["'][^"'\r\n]+["']\s*:\s*[a-zA-Z_]\w*\s*\(""")
_TOKEN = re.compile(
    rb"""[ \t\r\n]+|\#[^\r\n]*|"(?:[^"\\\r\n]|\\[^\r\n])*"|'(?:[^'\\\r\n]|\\[^\r\n])*'"""
    rb"""|->|[a-zA-Z_]\w*|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[][{}(),;:=<>]|."""
)
MAX_STATEMENT = 4 << 20


def statement(ctx, stops, allow_eof=False):
    """Return tokens through the stated delimiter, consuming only on success in the caller."""
    window = 1024
    while True:
        buf = bytes(ctx.peek(window))
        tokens = []
        for match in _TOKEN.finditer(buf):
            raw = match[0]
            if raw in (b"'", b'"'):
                break  # an open quote can span the current lookahead window
            if raw in stops:
                return tokens, raw, match.end()
            if raw[:1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
                tokens.append(raw)
        if len(buf) < window:
            reader = ctx.reader()
            if not tokens and allow_eof and reader.final_length() == ctx.tell() - reader.start() + len(buf):
                return [], None, len(buf)
            raise ctx.not_enough(len(buf) + 1, len(buf), "NNEF statement")
        if window == MAX_STATEMENT:
            raise pparse.UnsupportedFormatException("NNEF statement exceeds the parser's byte limit")
        window = min(window * 2, MAX_STATEMENT)


class Tokens:
    def __init__(self, tokens):
        self.tokens = tokens
        self.index = 0

    def peek(self, index=0):
        pos = self.index + index
        return self.tokens[pos] if pos < len(self.tokens) else None

    def take(self, expected=None):
        value = self.peek()
        if value is None or expected is not None and value != expected:
            raise pparse.UnsupportedFormatException(f"expected {expected!r} in NNEF statement")
        self.index += 1
        return value

    def identifier(self):
        token = self.take()
        if not re.fullmatch(rb"[a-zA-Z_]\w*", token):
            raise pparse.UnsupportedFormatException("expected NNEF identifier")
        return token.decode("ascii")

    def finish(self):
        if self.peek() is not None:
            raise pparse.UnsupportedFormatException("unexpected tokens in NNEF statement")

    def sequence(self, end, parse):
        items = []
        while self.peek() != end:
            items.append(parse())
            if self.peek() != b",":
                break
            self.take(b",")
        self.take(end)
        return items

    def value(self, depth=0):
        if depth == 64:
            raise pparse.UnsupportedFormatException("NNEF literal nesting exceeds the parser's limit")
        token = self.peek()
        if token in (b"[", b"("):
            end = b"]" if self.take() == b"[" else b")"
            return self.sequence(end, lambda: self.value(depth + 1))
        if token and token[:1] in (b"'", b'"'):
            return self.string()
        if token in (b"true", b"false"):
            return self.take() == b"true"
        if token and token[:1] in b"+-.0123456789":
            try:
                raw = self.take()
                return float(raw) if any(mark in raw for mark in (b".", b"e", b"E")) else int(raw)
            except ValueError:
                raise pparse.UnsupportedFormatException("invalid NNEF number") from None
        return {"ref": self.identifier()}

    def string(self):
        token = self.take()
        if len(token) < 2 or token[:1] not in (b"'", b'"') or token[:1] != token[-1:]:
            raise pparse.UnsupportedFormatException("expected an NNEF string")
        return token[1:-1].decode("utf-8", "surrogateescape")

    def call(self):
        kind = self.identifier()
        dtype = None
        if self.peek() == b"<":
            self.take(b"<")
            dtype = self.identifier()
            self.take(b">")
        self.take(b"(")

        def argument():
            name = None
            if self.peek(1) == b"=":
                name = self.identifier()
                self.take(b"=")
            return {"name": name, "value": self.value()}

        args = self.sequence(b")", argument)
        self.finish()
        return {"op_type": kind, "dtype": dtype, "arguments": args}
