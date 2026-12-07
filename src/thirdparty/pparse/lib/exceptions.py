"""Exceptions raised by the pparse parsing framework."""

from __future__ import annotations

from typing import Any, NoReturn, Optional


class EndOfDataException(Exception):
    """Raised when the end of the data currently available is reached.

    Args:
        message: Human readable description.
        offset: Absolute offset where more data was needed, if known.
        needed: Number of bytes needed at ``offset``, if known.
        available: Number of bytes that were available, if known.
    """


    def __init__(
        self,
        message: str = "",
        offset: Optional[int] = None,
        needed: Optional[int] = None,
        available: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.offset = offset
        self.needed = needed
        self.available = available


class EndOfNodeException(Exception):
    """Raised when the parser has finished processing the current node."""

    pass


class UnsupportedFormatException(Exception):
    """Raised when the observed data is not recognized by the parser.

    Args:
        message: Human readable description.
        offset: Absolute offset where the problem was found, if known.
    """


    def __init__(self, message: str = "", offset: Optional[int] = None) -> None:
        super().__init__(message)
        self.offset = offset


class BufferFullException(Exception):
    """Raised when a buffer cannot accept additional data."""

    pass


class NestedLoadError(RuntimeError):
    """A state loaded another node while ``Node.load()`` was running it (see ``set_strict_loads``)."""


# ----- nested loads -----

_strict_loads_override: Optional[bool] = None


def set_strict_loads(enabled: Optional[bool]) -> Optional[bool]:
    """Choose what ``Node.load()`` does when a state starts another load.

    A state must not call ``.load()`` or read ``.value`` of a node that is not loaded
    yet: it queues the node and reads it in a later state. A load started from inside
    a state step runs a second loop inside the first, which is what ``Node.load()``
    exists to avoid.

    Args:
        enabled: ``True``: raise ``NestedLoadError``. ``False``: log a warning (once
            per state class) and carry on. ``None``: follow ``PPARSE_STRICT_LOADS``.

    Returns:
        The previous setting, so a caller can put it back.
    """
    global _strict_loads_override
    previous, _strict_loads_override = _strict_loads_override, enabled
    return previous


def strict_loads_enabled() -> bool:
    """Whether a load started from inside a state step is an error.

    On when ``set_strict_loads(True)`` was called, or when the ``PPARSE_STRICT_LOADS``
    environment variable is ``1``/``true``/``yes``/``on``. The unit tests turn it on.
    """
    if _strict_loads_override is not None:
        return _strict_loads_override
    import os

    return os.environ.get("PPARSE_STRICT_LOADS", "").strip().lower() in ("1", "true", "yes", "on")


# ----- unexpected input (consistency plan phase 2 §5) -----

_debug_override: Optional[bool] = None


def set_debug(enabled: Optional[bool]) -> None:
    """Turn debug mode on/off for ``unexpected()`` (``None``: follow ``PPARSE_DEBUG``)."""
    global _debug_override
    _debug_override = enabled


def debug_enabled() -> bool:
    """Whether ``unexpected()`` drops into the debugger before raising.

    On when ``set_debug(True)`` was called, or when the ``PPARSE_DEBUG``
    environment variable is ``1``/``true``/``yes``.
    """
    if _debug_override is not None:
        return _debug_override
    import os

    return os.environ.get("PPARSE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def unexpected(message: str, node: Any = None, data: Any = None) -> NoReturn:
    """Report input a parser does not handle: raise ``UnsupportedFormatException``.

    Parsers call this where they used to call ``breakpoint()``: on data that
    doesn't fit the format, or on a format feature that isn't supported yet.
    In debug mode (``PPARSE_DEBUG=1`` or ``set_debug(True)``) it calls
    ``breakpoint()`` first, so the investigation workflow is one switch away.

    Args:
        message: What was unexpected.
        node: The node being parsed; its current offset is added to the message.
        data: Bytes (or text) being looked at; a short excerpt is added.

    Raises:
        UnsupportedFormatException: Always.
    """
    offset = None
    if node is not None:
        try:
            ctx = node.ctx()
            offset = ctx.tell() if ctx is not None else node.tell()
        except Exception:
            offset = None
    detail = message
    if offset is not None:
        detail += f" (offset {offset})"
    if data is not None:
        excerpt = data[:16]
        shown = excerpt.hex(" ") if isinstance(excerpt, (bytes, bytearray)) else repr(excerpt)
        more = "..." if len(data) > 16 else ""
        detail += f" [data: {shown}{more}]"
    if debug_enabled():
        breakpoint()
    raise UnsupportedFormatException(detail, offset=offset)
