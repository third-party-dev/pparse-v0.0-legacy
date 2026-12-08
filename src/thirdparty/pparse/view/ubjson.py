#!/usr/bin/env python3

from __future__ import annotations

import logging
import struct
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.ubjson import meta
from thirdparty.pparse.view.base import View


class TypedArray(NamedTuple):
    """Where one packed array is.

    Attributes:
        path: Keys and indices from the list of top-level values. In pairs form
            this is ``(entry,)``.
        dtype: ``int8`` .. ``float64`` or ``char``; numbers are big-endian.
        count: Number of elements.
        offset: Absolute offset of the first element.
        length: Bytes of all elements.
    """

    path: Tuple[Any, ...]
    dtype: str
    count: int
    offset: int
    length: int


_CONTAINERS = ("", "array", "object")


def _children(value: Any, pairs: bool) -> Iterator[Tuple[Any, Any]]:
    """``(path step, item)`` for the items of a array, object or stream value."""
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


class Ubjson(View):
    """UBJSON data.

    Nothing here loads a node by itself: deferred payloads stay on disk, and a
    partial tree (truncated data, an error, a load limit) is reported as far as
    it goes.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.ubjson"
    RESULT_KEY = "ubjson"
    DEFAULT_NAME = "unnamed.ubj"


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
    def values(self) -> List[Any]:
        """The top-level values (normally one)."""
        return self.root_node()._value


    @property
    def document(self) -> Any:
        """The first top-level value, or ``None`` if there is none."""
        return self.values[0] if self.values else None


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


    def typed_arrays(self) -> Iterator[TypedArray]:
        """Every packed array, in document order."""
        for link, node in self._walk():
            ctx = node.ctx()
            if ctx.kind == "typed":
                # size, not node.length(): XML resume can stretch the node's range.
                yield TypedArray(_path(link), meta.DTYPES[ctx.dtype], ctx.count, node.tell(), ctx.size)


    def decode(self, node: pparse.Node) -> List[Any]:
        """The elements of a packed array node, as a list (reads its payload)."""
        ctx = node.ctx()
        if ctx.kind != "typed":
            raise ValueError("not a typed array")
        data = node.value
        if ctx.dtype == "C":
            return list(data.decode("latin-1"))
        code = {"i": "b", "U": "B", "I": "h", "l": "i", "L": "q", "d": "f", "D": "d"}[ctx.dtype]
        return list(struct.unpack(f">{ctx.count}{code}", data))


    def coverage(self) -> Dict[str, int]:
        """How much of the data is in parsed elements.

        Returns:
            ``total`` bytes (as far as known), ``parsed`` bytes (complete
            elements, and headers of the arrays and objects entered) and the
            ``unparsed`` tail left by an error or truncation.
        """
        root = self.root_node()
        end = max(
            node.ctx().tell() for _, node in self._walk() if node.ctx().kind in _CONTAINERS
        )
        total = root._reader.known_length()
        parsed = end - root.tell()
        return {"total": total, "parsed": parsed, "unparsed": total - parsed}
