"""Memory admission hook (PLAN-scanner §9.3).

Large in-memory reads ask for room *before* they happen:

    pparse.memory.admit(nbytes, "zip inflate")

With no hook installed this costs one context-variable lookup. A scanner
installs a ``MemoryHook`` (its governor) with ``use_memory_hook(hook)``; the
hook evicts other work to make room, or raises ``MemoryBudgetExceeded``. The
framework calls ``admit`` from the ``NodeContext`` read helpers and from
``DerivedData``, so parsers need no changes to be governed.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Iterator, Optional

# Reads smaller than this are not worth an admission check (covered by the soft limit).
LARGE_READ = 1 << 20


class MemoryBudgetExceeded(Exception):
    """A large allocation was refused: it would exceed the memory limit.

    Attributes:
        requested: Bytes asked for.
        what: Description of the allocation.
    """


    def __init__(self, message: str, requested: int = 0, what: str = "") -> None:
        super().__init__(message)
        self.requested = requested
        self.what = what


class MemoryHook:
    """Interface of an admission hook (e.g. a scan's memory governor)."""


    def admit(self, nbytes: int, what: str = "") -> None:
        """Make room for ``nbytes`` or raise ``MemoryBudgetExceeded``."""
        raise NotImplementedError


_hook: contextvars.ContextVar[Optional[MemoryHook]] = contextvars.ContextVar("pparse_memory_hook", default=None)


def current_hook() -> Optional[MemoryHook]:
    """Return the installed hook, if any."""
    return _hook.get()


def admit(nbytes: int, what: str = "") -> None:
    """Ask the installed hook for room for ``nbytes`` (no-op without a hook or for small sizes)."""
    if nbytes < LARGE_READ:
        return
    hook = _hook.get()
    if hook is not None:
        hook.admit(nbytes, what)


@contextlib.contextmanager
def use_memory_hook(hook: Optional[MemoryHook]) -> Iterator[None]:
    """Install ``hook`` for the duration of the ``with`` block (this context only)."""
    token = _hook.set(hook)
    try:
        yield
    finally:
        _hook.reset(token)
