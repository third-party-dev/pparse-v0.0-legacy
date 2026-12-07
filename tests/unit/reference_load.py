"""The recursive ``Node.load`` driver as it was before TASK-82, kept as a test reference.

``Node.load`` used to call ``child.load()`` for every queued child, so each nesting
level of the data cost two Python frames. TASK-82 replaces it with a loop. This module
freezes the old algorithm (copied from ``lib/node.py`` at commit eaef956) so tests can run
the same input through both drivers and require identical behaviour: the same states in
the same order, the same tree, the same errors and the same ``RecursionControl`` effects.

Only the algorithm is frozen. It still calls the live helpers on ``Node`` and
``NodeContext`` (``_restart``, ``_capture_init``, ``_replay_from_ancestor``), which the
new driver uses too.

Do not "fix" this file: it is the definition of the old behaviour, quirks included.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, Optional

from thirdparty.pparse.lib import node as _node
from thirdparty.pparse.lib.constants import AGAIN, NEXT
from thirdparty.pparse.lib.exceptions import EndOfDataException, EndOfNodeException, UnsupportedFormatException
from thirdparty.pparse.lib.node import UNLOADED_VALUE, Node, RecursionControl
from thirdparty.pparse.lib.state import VALID_RESULTS


def reference_load(self: Node, recursion: Optional[RecursionControl] = None) -> Optional[Node]:
    """The pre-TASK-82 ``Node.load`` (recursive)."""
    ctx = self._ctx

    if ctx is None or (not ctx._state_stack and ctx._init_snapshot is None):
        if self._value is not UNLOADED_VALUE:
            return self
        return self._replay_from_ancestor()

    if self._value is not UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
        return self

    if recursion is not None:
        if recursion.stopped(self):
            return None
        recursion.increase_depth()

    if self._value is UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
        ctx._restart(self)

    if ctx._init_snapshot is None:
        ctx._capture_init(self)

    try:
        res = AGAIN
        while res in (AGAIN, NEXT):
            _reference_load_descendants(self, recursion)

            if res == NEXT and len(ctx._state_stack) > 1:
                ctx._pop_state()

            state = ctx.state()
            res = state.parse_data(self)
            if res not in VALID_RESULTS:
                raise UnsupportedFormatException(
                    f"{type(state).__name__}.parse_data returned {res!r} at offset {ctx.tell()} "
                    "(states must return AGAIN, NEXT or ASCEND, or raise)"
                )

        _reference_load_descendants(self, recursion)
        ctx._done = True

    except EndOfNodeException:
        ctx._done = True
    except EndOfDataException:
        raise
    except UnsupportedFormatException:
        raise

    finally:
        if recursion is not None:
            recursion.decrease_depth()

    return self


def _reference_load_descendants(self: Node, recursion: Optional[RecursionControl]) -> None:
    """The pre-TASK-82 ``Node._load_descendants``."""
    descendants = self.ctx()._descendants
    while descendants:
        child = descendants[0]
        child.load(recursion=recursion)
        if descendants and descendants[0] is child:
            descendants.pop(0)


@contextlib.contextmanager
def reference_driver() -> Iterator[None]:
    """Run ``Node.load`` (and so ``Node.value``) through the reference driver inside the block."""
    saved: Any = _node.Node.load
    _node.Node.load = reference_load  # type: ignore[method-assign]
    try:
        yield
    finally:
        _node.Node.load = saved  # type: ignore[method-assign]
