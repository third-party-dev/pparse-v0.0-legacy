"""Base classes for parser states, and the state return contract.

A parser is a state machine per node. ``Node.load()`` repeatedly calls the
top state's ``parse_data(node)`` and acts on the result. Children the state
queued are loaded after the state returns and before the node's next step:

- ``AGAIN``: run the top of the state stack again (usually after the state
  replaced itself with ``ctx._next_state(...)``).
- ``NEXT``: pop the top state if more than one is stacked, then run the new top.
- ``ASCEND``: the node is complete.

Two exceptions complete the contract:

- ``EndOfDataException``: not enough data *yet*. Raise it before consuming
  anything (the ``NodeContext`` read helpers do this), so the state can simply
  run again when more data is available.
- ``UnsupportedFormatException``: the data does not match the format.

``EndOfNodeException`` is still accepted as a synonym for ``ASCEND``; new code
should return ``ASCEND``. Any other return value is a bug in the state and
``Node.load()`` raises ``UnsupportedFormatException`` for it.

A state never loads a node itself (no ``load()``, no ``.value`` of an unloaded
node): it queues the node and lets a later state read it. ``Node.load()``
reports a state that does (``set_strict_loads``). A child the node cannot go
on without is queued as required (``NodeContext.queue(child, required=True)``
or ``new_node(..., queue=True, required=True)``), so that a caller's depth
limit does not skip it.

Each parser keeps its own base class (``class JsonParsingState(State)``):
``Parser`` discovers a parser's states by name from that base class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from .constants import AGAIN, ASCEND, NEXT

if TYPE_CHECKING:
    from .node import Node

VALID_RESULTS: Tuple[int, ...] = (AGAIN, NEXT, ASCEND)


class State:
    """Base class for parser states.

    Attributes:
        XML_FIELDS: Instance attributes saved with the state (XML ``resume``).
        XML_TRANSIENT: Instance attributes deliberately not saved.
        xml_resumable: ``False`` if the state cannot be saved mid-way; the node
            then restarts from its initial snapshot instead of resuming.
    """

    XML_FIELDS: Tuple[str, ...] = ()
    XML_TRANSIENT: Tuple[str, ...] = ()
    xml_resumable: bool = True


    def parse_data(self, node: Node) -> int:
        """Advance parsing of ``node``; return ``AGAIN``, ``NEXT`` or ``ASCEND``."""
        raise NotImplementedError()


class CompleteState(State):
    """Terminal state: the node is complete."""


    def parse_data(self, node: Node) -> int:
        return ASCEND
