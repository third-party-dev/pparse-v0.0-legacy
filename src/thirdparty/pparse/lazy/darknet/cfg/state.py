#!/usr/bin/env python3

# darknet/cfg/state.py

"""
Darknet ``.cfg`` states (docs/formats/FORMAT-darknet.md "cfg grammar"). One line per step.

    root:     Preamble (skip blank/comment lines, require [net]) -> SectionStart -> Next -> SectionStart ...
    section:  Header (the ``[type]`` line) -> Option (one option line per step) -> finish at the next ``[`` or the end

Every section is a queued required child node spanning its own bytes. Lines are stripped of every space, tab,
newline and carriage return (AlexeyAB's ``strip``; pjreddie keeps ``\\r``, recorded as ``crlf``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.darknet import meta

STRIP = re.compile(r"[ \t\n\r]")


class DarknetCfgParsingState(pparse.State):
    """Base class of darknet cfg parser states."""


class DarknetCfgParsingComplete(DarknetCfgParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def peek_line(ctx: pparse.NodeContext) -> Optional[Tuple[bytes, int, bool]]:
    """``(line, bytes to consume, terminated)`` of the next line without consuming; ``None`` at the true end.

    Raises ``EndOfDataException`` when the line may continue (no newline yet and the data may still grow).
    An unterminated fragment at the end of a final range is a line (plan D3).
    """
    window = 256
    while True:
        data = bytes(ctx.peek(window))
        found = data.find(b"\n")
        if found >= 0 and found <= meta.MAX_LINE:
            return data[:found], found + 1, True
        if len(data) > meta.MAX_LINE:
            raise _bad(f"darknet cfg line longer than {meta.MAX_LINE} bytes at offset {ctx.tell()}")
        if len(data) < window:
            reader = ctx.reader()
            final = hasattr(reader, "is_pending") and not reader.is_pending()
            if final and ctx.left() == len(data):
                return (data, len(data), False) if data else None
            raise ctx.not_enough(len(data) + 1, len(data), "darknet cfg line")
        window *= 4


def strip(raw: bytes) -> Tuple[str, bool]:
    """``(stripped text, had a carriage return)``."""
    text = raw.decode("utf-8", errors="replace")
    return STRIP.sub("", text), "\r" in text


def ignorable(text: str) -> bool:
    return not text or text[0] in "#;"


# ----- root -----


class DarknetCfgParsingPreamble(DarknetCfgParsingState):
    """Skip blank and comment lines; the first section must be [net] (not consumed)."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        found = peek_line(ctx)
        if found is None:
            raise _bad("darknet cfg has no [net] section")
        raw, used, terminated = found
        text, cr = strip(raw)
        if ignorable(text):
            ctx.skip(used)
            root["next_line"] += 1
            root["crlf"] = root["crlf"] or cr
            root["tail_unterminated"] = not terminated
            return pparse.AGAIN
        if not text.startswith("["):
            raise _bad(f"darknet cfg line {root['next_line']}: option before the first section")
        if meta.canonical(text.strip("[]")) != "net":
            raise _bad(f"darknet cfg line {root['next_line']}: first section is {text}, not [net]")
        ctx._next_state(DarknetCfgParsingSectionStart)
        return pparse.AGAIN


class DarknetCfgParsingSectionStart(DarknetCfgParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        value: Dict[str, Any] = dict(
            type="", header="", index=len(root["sections"]) - 1, line=root["next_line"], lines=0,
            options={}, duplicate_keys=[], warnings=[], errors=[], crlf=False, unterminated=False,
        )  # fmt: skip
        root["sections"].append(
            ctx.parser().new_node(node, value=value, state=DarknetCfgParsingHeader, queue=True, required=True)
        )
        ctx._next_state(DarknetCfgParsingNext)
        return pparse.AGAIN


class DarknetCfgParsingNext(DarknetCfgParsingState):
    """After a section: fold its facts into the root; complete at the end of the range."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        last = root["sections"][-1]._value
        root["next_line"] = last["line"] + last["lines"]
        root["crlf"] = root["crlf"] or last["crlf"]
        root["tail_unterminated"] = last["unterminated"]
        reader = ctx.reader()
        if hasattr(reader, "is_pending") and not reader.is_pending() and ctx.left() == 0:
            ctx._next_state(DarknetCfgParsingComplete)
            return pparse.ASCEND
        ctx.peek_exact(1, "darknet cfg section")  # more data may still come
        ctx._next_state(DarknetCfgParsingSectionStart)
        return pparse.AGAIN


# ----- sections -----


class DarknetCfgParsingHeader(DarknetCfgParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        sec = node._value
        found = peek_line(ctx)
        if found is None:
            raise _bad("darknet cfg: section header missing")
        raw, used, terminated = found
        text, cr = strip(raw)
        if not text.startswith("["):
            raise _bad(f"darknet cfg line {sec['line']}: expected a section header")
        ctx.skip(used)
        sec.update(header=text, type=meta.canonical(text.strip("[]")), lines=1, crlf=cr, unterminated=not terminated)
        ctx._next_state(DarknetCfgParsingOption)
        return pparse.AGAIN


class DarknetCfgParsingOption(DarknetCfgParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        sec = node._value
        found = peek_line(ctx)
        if found is not None:
            raw, used, terminated = found
            text, cr = strip(raw)
            if not text.startswith("["):
                ctx.skip(used)
                number = sec["line"] + sec["lines"]
                sec["lines"] += 1
                sec["crlf"] = sec["crlf"] or cr
                sec["unterminated"] = not terminated
                if not ignorable(text):
                    self._option(sec, number, text)
                return pparse.AGAIN
        ctx.finish(node)
        ctx._next_state(DarknetCfgParsingComplete)
        return pparse.ASCEND

    @staticmethod
    def _option(sec: Dict[str, Any], number: int, text: str) -> None:
        """Darknet ``read_option``: split at the first ``=``; first value of a key wins."""
        key, eq, value = text.partition("=")
        if eq and not value:
            sec["errors"].append(dict(line=number, text=text, error="option without a value dropped"))
            return
        if not eq:
            sec["warnings"].append(dict(line=number, text=text, warning="no '=': stored with no value"))
        if key in sec["options"]:
            sec["duplicate_keys"].append([key, value if eq else None])
        else:
            sec["options"][key] = value if eq else None
