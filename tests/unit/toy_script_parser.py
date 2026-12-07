"""A test-only parser whose input is a script for the ``Node.load`` driver (TASK-82).

Real parsers queue at most one child per state step and never finish with children
still queued, so they cannot show how the driver orders work in those cases. Here each
byte of the input tells the state what to do, which lets a test write the exact
situation it wants:

- ``a``-``z``: a local field. The letter is appended to the node's ``local`` list.
- ``(...)``: a child over the bytes between the parentheses, queued for the driver.
- ``{...}``: the same child, queued as required (TASK-85): the parent cannot go on without it.
- ``[...]``: the same child, but not queued (it stays unloaded until asked for).
- ``<...>``: a queued child with no known length: it starts here and reads until its own
  ``>``, so it can run out of data part way. It is created by a second state stacked on
  top, which returns ``NEXT`` with the child queued (the only way to get a ``NEXT`` and
  a child that can stop for more data in the same step).
- ``*...>``: the same as ``<...>``, queued as required.
- ``R``: read ``.value`` of the newest child and append the length of its ``local``
  list. If that child is not loaded yet, this is a state loading a node, which states
  must not do.
- ``~...>``: the same kind of child, queued by a step that then returns ``ASCEND``: the
  node has finished its own work and is only waiting for that child.
- ``;``: end this state step (return ``AGAIN``).
- ``+``: stack a second state on top, then end the step. That state appends ``+`` to
  ``local`` and returns ``NEXT``.
- ``^``: return ``ASCEND`` now, whatever is left or queued.
- ``!``: raise ``EndOfNodeException`` now.
- ``#``: raise ``UnsupportedFormatException`` now.
- ``?``: return a value that is not a valid state result.
- ``.``: the end of the document (root only): return ``ASCEND``.

A bracketed child ends at the end of its bytes. The root ends at ``.`` and a ``<`` child
at ``>``; running out of bytes before that raises ``EndOfDataException``, as does a ``(``
or ``[`` whose closing bracket has not arrived. Every instruction is consumed only once it is carried out, so a
step can always run again.

A node's value is ``{"local": [...], "kids": [...]}``; ``kids`` holds the child nodes in
file order.
"""

from __future__ import annotations

from typing import Any, List, Optional, Type

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.exceptions import EndOfNodeException
from thirdparty.pparse.lib.node import UNLOADED_VALUE

MODULE = "toy.script"
WINDOW = 1 << 16
OPEN = {ord("("): ord(")"), ord("["): ord("]"), ord("{"): ord("}")}

# Appended to by every step: (node offset, len(local), number of kids, kids loaded so far).
# Lets a test see what a node knew at the moment each of its steps began.
LOG: List[Any] = []


class ScriptState(pparse.State):
    """Base class of the script states."""


class ScriptComplete(ScriptState, pparse.CompleteState):
    """Terminal state."""


class ScriptPushed(ScriptState):
    """The state ``+`` stacks: leave a mark and ask the driver to pop it."""

    def parse_data(self, node: pparse.Node) -> int:
        node._value["local"].append("+")
        return pparse.NEXT


class ScriptOpen(ScriptState):
    """The state ``<`` stacks: queue a child that starts here and has no known length, then ``NEXT``."""

    REQUIRED = False

    def parse_data(self, node: pparse.Node) -> int:
        kid = node.ctx().parser().new_node(node, state=ScriptRunOpen, queue=True, required=self.REQUIRED)
        node._value["kids"].append(kid)
        return pparse.NEXT


class ScriptOpenRequired(ScriptOpen):
    """The state ``*`` stacks: ``ScriptOpen`` with the child queued as required."""

    REQUIRED = True


def _closing(window: bytes, start: int) -> int:
    """Index of the bracket that closes the one at ``start`` (-1 if it is not in ``window``)."""
    depth = 0
    for i in range(start, len(window)):
        byte = window[i]
        if byte in OPEN:
            depth += 1
        elif byte in OPEN.values():
            depth -= 1
            if depth == 0:
                return i
    return -1


class ScriptRun(ScriptState):
    """Carry out instructions up to the end of the step."""

    OPEN_ENDED = False

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        if node._value is UNLOADED_VALUE:
            node._value = {"local": [], "kids": []}
        value = node._value
        loaded = sum(1 for kid in value["kids"] if kid._value is not UNLOADED_VALUE)
        LOG.append((node.tell(), len(value["local"]), len(value["kids"]), loaded))
        while True:
            window = ctx.peek(WINDOW)
            if not window:
                if ctx._parent is None or self.OPEN_ENDED:
                    raise ctx.not_enough(1, 0, "script instruction")
                ctx._next_state(ScriptComplete)
                return pparse.ASCEND
            byte = window[0]
            char = chr(byte)
            if byte in OPEN:
                end = _closing(window, 0)
                if end < 0:
                    raise ctx.not_enough(len(window) + 1, len(window), "script child")
                ctx.skip(1)
                reader = pparse.Range(ctx.reader().cursor(), end - 1)
                ctx.skip(end)
                kid = ctx.parser().new_node(
                    node, state=ScriptRun, reader=reader, queue=char in "({", required=char == "{"
                )
                value["kids"].append(kid)
                continue
            ctx.skip(1)
            if char == ";":
                return pparse.AGAIN
            if char == "+":
                ctx._next_states([ScriptPushed, ScriptRun])
                return pparse.AGAIN
            if char == "~":
                kid = ctx.parser().new_node(node, state=ScriptRunOpen, queue=True)
                value["kids"].append(kid)
                ctx._next_state(ScriptComplete)
                return pparse.ASCEND
            if char == "<" or char == "*":
                ctx._next_states([ScriptOpen if char == "<" else ScriptOpenRequired, type(self)])
                return pparse.AGAIN
            if char == ">" and self.OPEN_ENDED:
                ctx.finish(node)
                ctx._next_state(ScriptComplete)
                return pparse.ASCEND
            if char == "R":
                value["local"].append(len(value["kids"][-1].value["local"]))
                continue
            if char == "^":
                return pparse.ASCEND
            if char == ".":
                ctx._next_state(ScriptComplete)
                return pparse.ASCEND
            if char == "!":
                raise EndOfNodeException("script said so")
            if char == "#":
                raise pparse.UnsupportedFormatException(f"script said so at offset {ctx.tell() - 1}")
            if char == "?":
                return 99
            value["local"].append(char)


class ScriptRunOpen(ScriptRun):
    """``ScriptRun`` for a ``<`` child: it ends at ``>`` and then moves its parent past itself."""

    OPEN_ENDED = True


@pparse.parser_factory(MODULE)
def configure_pparser(**kwargs: Any) -> Type[pparse.Parser]:
    class Parser(pparse.Parser):
        def __init__(self, source: pparse.Extraction, id: str = "script") -> None:
            super().__init__(source, id, ScriptState)

        def make_root_node(self, parent: Optional[pparse.Node] = None, **_: Any) -> pparse.Node:
            return self.new_node(parent, state=ScriptRun, reader=self._source.open())

    return Parser
