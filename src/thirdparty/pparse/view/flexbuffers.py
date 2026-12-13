#!/usr/bin/env python3

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flexbuffers import meta
from thirdparty.pparse.lazy.flexbuffers.state import MAX_KEY
from thirdparty.pparse.view.base import View


class Region(NamedTuple):
    """One run of the data.

    Attributes:
        offset: Absolute offset.
        length: Bytes.
        kind: ``root``, ``map``, ``vector``, ``keys``, ``key``, ``string``,
            ``blob``, ``indirect``, ``typed`` or ``opaque`` (not located).
        path: Keys and indices from the root value.
    """

    offset: int
    length: int
    kind: str
    path: Tuple[Any, ...] = ()


def _path(link: Any) -> Tuple[Any, ...]:
    parts = []
    while link is not None:
        link, step = link
        parts.append(step)
    return tuple(reversed(parts))


def _entries(node: pparse.Node) -> Iterator[Tuple[Any, Any]]:
    """``(step, item)`` for the elements of a loaded vector or map node."""
    value = node._value
    if isinstance(value, dict):
        yield from value.items()
    elif node.ctx().kind == "map":
        for index, (key, item) in enumerate(value):
            yield key if isinstance(key, str) else index, item
    else:
        yield from enumerate(value)


def _loaded_container(node: pparse.Node) -> bool:
    return node.ctx().kind in ("vector", "map") and node.is_loaded()


class Flexbuffers(View):
    """FlexBuffers data.

    Only ``to_python(load=True)`` loads nodes: deferred payloads stay on disk, and
    a partial tree (missing data, a load limit) is reported as far as it goes.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.flexbuffers"
    RESULT_KEY = "flexbuffers"
    DEFAULT_NAME = "unnamed.flexbuffers"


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
    def document(self) -> Any:
        """The root value (a node for containers), or ``None`` if the root was not read."""
        root = self.root_node()._value
        return root.get("value") if isinstance(root, dict) else None


    def to_python(self, load: bool = False, max_values: int = 1_000_000) -> Any:
        """The root value as plain Python objects.

        Args:
            load: Load unloaded nodes (those whose data is missing stay unloaded).
            max_values: Most values to build; shared values are unfolded.

        Raises:
            ValueError: If the tree has more than ``max_values`` values.
        """
        result: List[Any] = [None]
        work: List[Tuple[Any, Any, Any]] = [(self.document, result, 0)]
        count = 0
        while work:
            item, holder, slot = work.pop()
            count += 1
            if count > max_values:
                raise ValueError(f"more than {max_values} values")
            if isinstance(item, pparse.Node):
                if load and not item.is_loaded():
                    try:
                        item.load(pparse.RecursionControl(max_depth=0))
                    except pparse.EndOfDataException:
                        pass
                item = item._value
            if isinstance(item, dict):
                built: Any = dict.fromkeys(item)
                work.extend((v, built, k) for k, v in item.items())
            elif isinstance(item, list):
                built = [None] * len(item)
                work.extend((v, built, i) for i, v in enumerate(item))
            else:
                built = item
            holder[slot] = built
        return result[0]


    def _walk(self) -> Iterator[Tuple[Any, pparse.Node]]:
        """``(path link, node)`` for every value node in document order (a loop: any depth)."""
        document = self.document
        stack: List[Tuple[Any, pparse.Node]] = [(None, document)] if isinstance(document, pparse.Node) else []
        while stack:
            link, node = stack.pop()
            yield link, node
            if _loaded_container(node):
                found = [((link, step), item) for step, item in _entries(node) if isinstance(item, pparse.Node)]
                stack.extend(reversed(found))


    def issues(self) -> Iterator[Tuple[Tuple[Any, ...], str]]:
        """``(path, message)`` for invalid references and maps whose keys vector has another size."""
        for link, node in self._walk():
            ctx = node.ctx()
            if ctx.kind == "invalid":
                yield _path(link), node._value["invalid"]
            elif ctx.kind == "map" and node.is_loaded():
                if ctx.keys_count != ctx.count:
                    yield _path(link), f"map has {ctx.count} values and {ctx.keys_count} keys"
                for _, key_node in ctx.key_ref_info:
                    if key_node.ctx().kind == "invalid" and key_node.is_loaded():
                        yield _path(link), "bad key: " + key_node._value["invalid"]


    # ----- regions -----
    def _read(self, offset: int, length: int) -> Optional[bytes]:
        """Bytes at buffer ``offset``, or ``None`` when they are not stored."""
        ctx = self.root_node().ctx()
        reader = self._extraction.open()
        if offset < 0 or ctx.in_hole(reader.tell() + offset, length):
            return None
        data = bytes(reader.data().open(reader.tell() + offset).peek(length))
        return data if len(data) == length else None


    def _pointed(self, base: int, slot_at: int, width: int, kind_byte: int, path: Any) -> Iterator[Region]:
        """The region of a value that has no node, found again through the slot that points at it."""
        ftype, target_width = meta.packed(kind_byte)
        if ftype not in (meta.KEY, meta.STRING, meta.BLOB) and ftype not in meta.INDIRECT:
            return
        slot = self._read(slot_at, width)
        if slot is None:
            return
        target = slot_at - meta.uint(slot)
        if ftype in meta.INDIRECT:
            yield Region(base + target, target_width, "indirect", path)
        elif ftype == meta.KEY:
            length = 0
            while length <= MAX_KEY:
                byte = self._read(target + length, 1)
                if byte in (None, b"\0"):
                    break
                length += 1
            yield Region(base + target, length + 1, "key", path)
        else:
            size = self._read(target - target_width, target_width)
            if size is not None:
                length = target_width + meta.uint(size) + (ftype == meta.STRING)
                kind = "string" if ftype == meta.STRING else "blob"
                yield Region(base + target - target_width, length, kind, path)


    def regions(self) -> Iterator[Region]:
        """Every run of the data the tree has located (a shared one once per reference)."""
        root = self.root_node()._value
        if not isinstance(root, dict) or "value" not in root:
            return
        reader = self._extraction.open()
        base, size = reader.tell(), reader.left()
        width = root["root_width"]
        yield Region(base + size - 2 - width, width + 2, "root")
        if not isinstance(root["value"], pparse.Node):
            yield from self._pointed(base, size - 2 - width, width, root["root_type"], ())

        for link, node in self._walk():
            ctx = node.ctx()
            path = _path(link)
            width, target = ctx.byte_width, ctx.target
            prefix = meta.prefix_len(ctx.ftype, width) if ctx.kind != "invalid" else 0
            if ctx.kind == "typed" and ctx.size >= 0:
                yield Region(base + target - prefix, prefix + ctx.size, "typed", path)
            elif ctx.kind in ("string", "blob") and ctx.size >= 0:
                yield Region(base + target - prefix, prefix + ctx.size + (ctx.kind == "string"), ctx.kind, path)
            elif ctx.kind == "key" and ctx.size >= 0:
                yield Region(base + target, ctx.size + 1, "key", path)
            elif ctx.kind == "indirect" and node.is_loaded():
                yield Region(base + target, width, "indirect", path)
            elif _loaded_container(node):
                yield from self._container(base, node, path)


    def _container(self, base: int, node: pparse.Node, path: Tuple[Any, ...]) -> Iterator[Region]:
        ctx = node.ctx()
        width, target, count = ctx.byte_width, ctx.target, ctx.count
        is_map = ctx.kind == "map"
        typed_keys = ctx.ftype in meta.KEY_VECTORS
        prefix = meta.prefix_len(ctx.ftype, width)
        extent = count * width + (0 if typed_keys else count)
        yield Region(base + target - prefix, prefix + extent, ctx.kind, path)
        if is_map:
            yield Region(
                base + ctx.keys_target - ctx.keys_width, (ctx.keys_count + 1) * ctx.keys_width, "keys", path
            )
            for _, key_node in ctx.key_ref_info:
                if key_node.ctx().kind == "key" and key_node.ctx().size >= 0:
                    yield Region(key_node.tell(), key_node.ctx().size + 1, "key", path)
        for index, (step, item) in enumerate(_entries(node)):
            if isinstance(item, pparse.Node):
                continue
            if typed_keys:
                kind_byte = meta.KEY << 2
            else:
                found = self._read(target + count * width + index, 1)
                if found is None:
                    continue
                kind_byte = found[0]
            yield from self._pointed(base, target + index * width, width, kind_byte, path + (step,))


    def coverage(self) -> Dict[str, Any]:
        """How much of the data is located.

        Returns:
            ``total`` bytes, ``located`` bytes and ``opaque``: the runs (as
            ``Region``) that nothing located refers to. What they hold is not known.
        """
        reader = self._extraction.open()
        base, total = reader.tell(), reader.left()
        located, end, opaque = 0, base, []
        for start, length in sorted((r.offset, r.length) for r in self.regions()):
            if start > end:
                opaque.append(Region(end, start - end, "opaque"))
            if start + length > end:
                located += start + length - max(start, end)
                end = start + length
        if end < base + total:
            opaque.append(Region(end, base + total - end, "opaque"))
        return {"total": total, "located": located, "opaque": opaque}
