"""Run nested work from a loop instead of with nested calls.

pparse walks trees whose depth is chosen by the data it reads, so code that
walks them must not use one Python call per level (a deep file would end in
``RecursionError``). The XML writer and reader (``lib/xmlio.py``) and the
dumper (``dump.py``) are written as *steps*: a method that needs nested work
done is a generator that yields the generator for that work, and ``drive``
runs them from one loop with the pending steps in a list.

    def _write_list(self, items):          # a step
        self.start("list")
        for item in items:
            yield self._write_item(item)   # instead of: self._write_item(item)
        self.end("list")

    drive(writer._write_list(items))

A step's ``return`` value is what its ``yield`` evaluates to in the step that
asked for it, and what ``drive`` returns for the outermost step.
"""

from __future__ import annotations

from typing import Any, Generator, List, Optional

# What a method written as a step returns.
Steps = Generator[Any, Any, Any]


def drive(steps: Steps) -> Any:
    """Run ``steps`` and every step it yields, and return its result.

    An exception raised by a step is thrown into the step that yielded it, so
    ``try``/``finally`` blocks and ``except`` clauses work as they do with
    calls. The traceback keeps where the error was raised and the outermost
    steps; it does not grow with the nesting depth.
    """
    stack: List[Steps] = [steps]
    value: Any = None
    error: Optional[BaseException] = None
    raised_first: Optional[BaseException] = None  # the error being passed up, and
    origin: Any = None  # its traceback where it was first caught here
    while stack:
        top = stack[-1]
        try:
            if error is not None:
                passing, error = error, None
                step = top.throw(passing.with_traceback(origin))
            else:
                step = top.send(value)
        except StopIteration as stop:
            stack.pop()
            value = stop.value
            continue
        except BaseException as e:
            stack.pop()
            if not stack:
                raise
            if e is not raised_first:  # a new error, or a step replaced the one passing through
                raised_first, origin = e, e.__traceback__
            error = e
            continue
        stack.append(step)
        value = None
        raised_first = origin = None
    return value
