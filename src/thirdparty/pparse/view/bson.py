#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Payload(NamedTuple):
    """Where one string or binary payload is.

    Attributes:
        path: Keys and indices from the list of top-level documents. In pairs
            form this is ``(entry,)``.
        kind: ``str`` or ``binary``.
        subtype: The binary subtype, ``None`` for a string.
        offset: Absolute offset of the payload.
        length: Payload length.
    """

    path: Tuple[Any, ...]
    kind: str
    subtype: Optional[int]
    offset: int
    length: int


_CONTAINERS = ("", "document", "array", "code_w_s")


def _children(value: Any, pairs: bool) -> Iterator[Tuple[Any, Any]]:
    """``(path step, item)`` for the items of a document, array or stream value."""
    if pairs:
        for index, entry in enumerate(value):
            yield index, entry[1]
    elif isinstance(value, dict):
        yield from value.items()
    else:
        yield from enumerate(value)


def _path(link: Any) -> Tuple[Any, ...]:
    """Flatten a ``(parent link, step)`` chain."""
    parts = []
    while link is not None:
        link, step = link
        parts.append(step)
    return tuple(reversed(parts))


class Bson(View):
    """BSON data.

    Nothing here loads a node: deferred payloads stay on disk, and a partial
    tree (truncated data, an error, a load limit) is reported as far as it goes.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.bson"
    RESULT_KEY = "bson"
    DEFAULT_NAME = "unnamed.bson"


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
    def documents(self) -> List[Any]:
        """The top-level documents."""
        return self.root_node()._value


    @property
    def document(self) -> Any:
        """The first top-level document, or ``None`` if there is none."""
        return self.documents[0] if self.documents else None


    def _walk(self) -> Iterator[Tuple[Any, pparse.Node]]:
        """``(path link, node)`` for every node in document order (a loop: any depth)."""
        stack: List[Tuple[Any, pparse.Node]] = [(None, self.root_node())]
        while stack:
            link, node = stack.pop()
            yield link, node
            ctx = node.ctx()
            if ctx.kind in _CONTAINERS and node.is_loaded():
                found = [
                    ((link, step), item)
                    for step, item in _children(node._value, ctx.pairs)
                    if isinstance(item, pparse.Node)
                ]
                stack.extend(reversed(found))


    def payloads(self) -> Iterator[Payload]:
        """Every string and binary payload that has a node, in document order.

        A string or subtype 0 binary no longer than ``defer_bytes`` is a plain
        value and is not listed; open with ``defer_bytes=0`` to list every
        non-empty one. Binaries of other subtypes are always listed.
        """
        for link, node in self._walk():
            ctx = node.ctx()
            # size, not node.length(): XML resume can stretch the node's range.
            if ctx.kind in ("str", "bytes"):
                kind, subtype = ("str", None) if ctx.kind == "str" else ("binary", 0)
                yield Payload(_path(link), kind, subtype, node.tell(), ctx.size)
            elif ctx.kind == "binary" and "data" in node._value:
                data = node._value["data"]
                yield Payload(_path(link), "binary", node._value["subtype"], data.tell(), data.ctx().size)


    def coverage(self) -> Dict[str, int]:
        """How much of the data is in parsed elements.

        Returns:
            ``total`` bytes (as far as known), ``parsed`` bytes (complete
            elements, and headers of the documents entered) and the
            ``unparsed`` tail left by an error or truncation.
        """
        root = self.root_node()
        end = max(
            node.ctx().tell() for _, node in self._walk() if node.ctx().kind in ("", "document", "array")
        )
        total = root._reader.known_length()
        parsed = end - root.tell()
        return {"total": total, "parsed": parsed, "unparsed": total - parsed}
