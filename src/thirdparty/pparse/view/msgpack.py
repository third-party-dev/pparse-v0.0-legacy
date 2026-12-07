#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Payload(NamedTuple):
    """Where one str, bin or ext payload is.

    Attributes:
        path: Keys and indices from the list of top-level objects. In a map in
            pairs form this is ``(entry, 0)`` for a key and ``(entry, 1)`` for a value.
        kind: ``str``, ``bin`` or ``ext``.
        ext_type: The ext type, ``None`` for str and bin.
        offset: Absolute offset of the payload (after the element header).
        length: Payload length.
    """

    path: Tuple[Any, ...]
    kind: str
    ext_type: Optional[int]
    offset: int
    length: int


def _children(value: Any, pairs: bool) -> Iterator[Tuple[Tuple[Any, ...], Any]]:
    """``(path steps, item)`` for the items of an array, map or stream value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield (key,), item
    elif pairs:
        for index, entry in enumerate(value):
            for side, item in enumerate(entry):
                yield (index, side), item
    else:
        for index, item in enumerate(value):
            yield (index,), item


def _path(link: Any) -> Tuple[Any, ...]:
    """Flatten a ``(parent link, steps)`` chain."""
    parts = []
    while link is not None:
        link, steps = link
        parts.append(steps)
    return tuple(step for steps in reversed(parts) for step in steps)


class Msgpack(View):
    """MessagePack data.

    Nothing here loads a node: deferred payloads stay on disk, and a partial
    tree (truncated data, an error, a load limit) is reported as far as it goes.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.msgpack"
    RESULT_KEY = "msgpack"
    DEFAULT_NAME = "unnamed.msgpack"


    def __init__(
        self,
        extraction: Optional[pparse.BytesExtraction] = None,
        tolerant: bool = True,
        defer_bytes: Optional[int] = None,
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._defer_bytes = defer_bytes


    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {} if self._defer_bytes is None else {"defer_bytes": self._defer_bytes}


    @property
    def objects(self) -> List[Any]:
        """The top-level objects (normally one)."""
        return self.root_node()._value


    @property
    def document(self) -> Any:
        """The first top-level object, or ``None`` if there is none."""
        return self.objects[0] if self.objects else None


    def _walk(self) -> Iterator[Tuple[Any, pparse.Node]]:
        """``(path link, node)`` for every node in document order (a loop: any depth)."""
        stack: List[Tuple[Any, pparse.Node]] = [(None, self.root_node())]
        while stack:
            link, node = stack.pop()
            yield link, node
            ctx = node.ctx()
            if ctx.kind in ("", "array", "map"):
                found = [
                    ((link, steps), item)
                    for steps, item in _children(node._value, ctx.pairs)
                    if isinstance(item, pparse.Node)
                ]
                stack.extend(reversed(found))


    def payloads(self) -> Iterator[Payload]:
        """Every str, bin and ext payload that has a node, in document order.

        A str or bin no longer than ``defer_bytes`` is a plain value in the tree
        and has no node, so it is not listed; open with ``defer_bytes=0`` to list
        every non-empty one. Ext values are always listed.
        """
        for link, node in self._walk():
            ctx = node.ctx()
            if ctx.kind in ("str", "bin"):
                # size, not node.length(): XML resume can stretch the node's range.
                yield Payload(_path(link), ctx.kind, None, node.tell(), ctx.size)
            elif ctx.kind == "ext" and "data" in node._value:
                data = node._value["data"]
                yield Payload(_path(link), "ext", node._value["ext_type"], data.tell(), data.ctx().size)


    def coverage(self) -> Dict[str, int]:
        """How much of the data is in parsed elements.

        Returns:
            ``total`` bytes (as far as known), ``parsed`` bytes (complete
            elements, and headers of the arrays and maps entered) and the
            ``unparsed`` tail left by an error or truncation.
        """
        root = self.root_node()
        end = max(node.ctx().tell() for _, node in self._walk() if node.ctx().kind in ("", "array", "map"))
        total = root._reader.known_length()
        parsed = end - root.tell()
        return {"total": total, "parsed": parsed, "unparsed": total - parsed}
