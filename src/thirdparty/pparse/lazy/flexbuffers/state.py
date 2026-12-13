"""FlexBuffers parser states.

Children are found by backwards offsets, so each read seeks: nothing is consumed
and a step can always run again. Every offset, count and size is checked against
the data before it is used, and a step reads only the piece it needs (a trailer,
a prefix, one slot, one key or one payload), never the buffer.

Missing data (a hole of a sparse file, or bytes not there yet) leaves only the
node that points into it unloaded: when that happens while its parent is loading
it, the step ends the node without a value (as ``unload()`` leaves it) so that its
siblings still parse; loading the node itself raises ``EndOfDataException``.

Limits against sharing (a few bytes can describe a huge tree): ``max_nodes``
bounds the nodes made, 16 times as many the container elements decoded, and past
a byte budget payloads are no longer read eagerly. All are further bounded by the
data size.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flexbuffers import meta

_KEY_WINDOW = 4096
MAX_KEY = 1 << 20
_EAGER_FLOOR = 64 << 20


class _Missing(Exception):
    """The bytes at ``offset`` are not there."""

    def __init__(self, offset: int, length: int) -> None:
        super().__init__(offset, length)
        self.offset = offset
        self.length = length


class _Bad(Exception):
    """A reference breaks a rule; the message is the reason."""


class _Source:
    """The buffer of one parser: bounded random reads, in buffer offsets."""

    def __init__(self, ctx: pparse.NodeContext) -> None:
        self.ctx = ctx
        reader = ctx.parser().source().open()
        self.base = reader.tell()
        if isinstance(reader, pparse.Range):
            if reader.is_pending():
                raise ctx.not_enough(1, 0, "FlexBuffers data of unknown length")
            self.size = reader.left()
        else:
            self.size = reader.data().length - self.base
        self.data = reader.data()


    def need(self, offset: int, length: int) -> None:
        """Check that a span is stored, reading nothing."""
        if length and self.ctx.in_hole(self.base + offset, length):
            raise _Missing(offset, length)


    def read(self, offset: int, length: int) -> bytes:
        if not length:
            return b""
        self.need(offset, length)
        data = bytes(self.data.open(self.base + offset).peek(length))
        if len(data) < length:
            raise _Missing(offset, length)
        return data


    def uint(self, offset: int, width: int) -> int:
        return meta.uint(self.read(offset, width))


    def key(self, offset: int) -> bytes:
        """The bytes of the key at ``offset``, without its NUL."""
        parts, pos, window = [], offset, 64
        while pos - offset <= MAX_KEY:
            if pos >= self.size:
                raise _Bad("key has no NUL")
            want = min(window, self.size - pos)
            found = self.data.data_extent(self.base + pos)
            if found is None or found[1] <= self.base + pos:
                raise _Missing(pos, want)
            want = min(want, found[1] - self.base - pos)
            chunk = self.read(pos, want)
            end = chunk.find(0)
            if end >= 0:
                parts.append(chunk[:end])
                return b"".join(parts)
            parts.append(chunk)
            pos += want
            window = min(window * 4, _KEY_WINDOW)
        raise _Bad(f"key longer than {MAX_KEY} bytes")


def offset_target(slot: int, value: int, limit: int, prefix: int) -> int:
    """The target of the offset ``value`` stored at ``slot``; it must be below ``limit``.

    ``limit`` is the holding container's target, which rules out cycles. (An offset
    of 0 is legal: an empty keys vector, or an empty value as the root.)
    """
    target = slot - value
    if target >= limit:
        raise _Bad("offset does not point backwards past its container")
    if target - prefix < 0:
        raise _Bad("target starts before the data")
    return target


# ----- budgets -----


def _budget(parser: pparse.Parser, src: _Source) -> Any:
    budget = parser._budget
    if budget is None:
        limit = min(parser.max_nodes, 64 * src.size)
        budget = parser._budget = {
            "nodes": limit,
            "values": min(16 * parser.max_nodes, 64 * src.size),
            "bytes": 16 * src.size + _EAGER_FLOOR,
        }
    return budget


def _take(parser: pparse.Parser, src: _Source, what: str, amount: int) -> bool:
    budget = _budget(parser, src)
    if amount > budget[what]:
        return False
    budget[what] -= amount
    return True


# ----- nodes -----


def _new(
    node: pparse.Node,
    src: _Source,
    offset: int,
    kind: str,
    state: Any,
    value: Any = pparse.UNLOADED_VALUE,
    length: Optional[int] = None,
    queue: bool = False,
    **fields: Any,
) -> pparse.Node:
    """A child node starting at buffer ``offset``. With a ``value`` it is complete at once."""
    reader: Any = src.data.open(src.base + offset)
    child = node.ctx().parser().new_node(
        node, value=value, state=state, reader=reader, length=length, queue=queue, kind=kind, **fields
    )
    if value is not pparse.UNLOADED_VALUE:
        child.ctx()._done = True
    return child


def _invalid_value(reason: str, ftype: int, byte_width: int, slot: bytes) -> dict:
    return {"invalid": reason, "ftype": ftype, "byte_width": byte_width, "slot": slot}


def _invalid(node: pparse.Node, src: _Source, slot_at: int, slot: bytes, ftype: int, width: int, reason: str) -> Any:
    return _new(
        node,
        src,
        slot_at,
        "invalid",
        FlexbuffersParsingComplete,
        value=_invalid_value(reason, ftype, width, slot),
        length=len(slot),
        ftype=ftype,
        byte_width=width,
    )


def _text(data: bytes) -> Any:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data


def key_value(node: pparse.Node, src: _Source, target: int) -> Tuple[Any, bytes]:
    """``(value, raw bytes)`` of the key at ``target``; raises ``_Missing`` or ``_Bad``."""
    raw = src.key(target)
    if not _take(node.ctx().parser(), src, "bytes", len(raw)):
        raise _Bad("keys exceed the byte limit")
    return _text(raw), raw


def _reference(node: pparse.Node, src: _Source, slot_at: int, slot: bytes, kind_byte: int, limit: int) -> Any:
    """The value (plain or a child node) of one slot of ``node``'s container.

    Args:
        slot_at: Offset of the slot; ``slot`` its bytes.
        kind_byte: Packed type of the value.
        limit: Target of the container holding the slot.
    """
    ftype, width = meta.packed(kind_byte)
    parser = node.ctx().parser()
    try:
        if ftype not in meta.NAMES:
            raise _Bad("unassigned type code")

        if ftype in meta.INLINE:
            if not meta.float_ok(ftype, len(slot)):
                raise _Bad("float of width 1 or 2 has no defined encoding")
            return meta.scalar(ftype, slot)

        prefix = meta.prefix_len(ftype, width)
        target = offset_target(slot_at, meta.uint(slot), limit, prefix)
        fields = {"ftype": ftype, "byte_width": width, "target": target}

        def child(offset: int, kind: str, state: Any, **kwargs: Any) -> pparse.Node:
            if not _take(parser, src, "nodes", 1):
                raise _Bad("node limit (max_nodes) reached")
            return _new(node, src, offset, kind, state, **fields, **kwargs)

        if ftype == meta.MAP or ftype == meta.VECTOR or ftype in meta.KEY_VECTORS:
            kind = "map" if ftype == meta.MAP else "vector"
            return child(target - prefix, kind, FlexbuffersParsingHeader, queue=True)

        element = meta.INDIRECT.get(ftype)
        if element is not None:
            if not meta.float_ok(element, width):
                raise _Bad("float of width 1 or 2 has no defined encoding")
            if target + width > src.size:
                raise _Bad("value runs past the end of the data")
            try:
                return meta.scalar(element, src.read(target, width))
            except _Missing:
                return child(target, "indirect", FlexbuffersParsingPayload, length=width, size=width)

        if ftype == meta.KEY:
            if target >= src.size:
                raise _Bad("target past the end of the data")
            try:
                value, raw = key_value(node, src, target)
            except _Missing:
                return child(target, "key", FlexbuffersParsingPayload)
            if isinstance(value, str):
                return value
            return child(target, "key", FlexbuffersParsingComplete, value=raw, length=len(raw) + 1, size=len(raw))

        typed = meta.typed_vector(ftype)
        if typed is not None:
            element, fixed = typed
            if not meta.float_ok(element, width):
                raise _Bad("float of width 1 or 2 has no defined encoding")
            try:
                count = fixed if fixed is not None else src.uint(target - width, width)
            except _Missing:
                return child(target - prefix, "typed", FlexbuffersParsingTyped)
            size = count * width
            if target + size > src.size:
                raise _Bad("elements run past the end of the data")
            fields.update(count=count, size=size)
            made = child(target - prefix, "typed", FlexbuffersParsingTyped, length=prefix + size)
            if size <= parser.defer_bytes and _take(parser, src, "bytes", size):
                try:
                    made._value = meta.scalars(element, width, src.read(target, size))
                    made.ctx()._next_state(FlexbuffersParsingComplete)
                    made.ctx()._done = True
                except _Missing:
                    pass
            return made

        # STRING or BLOB
        name = "string" if ftype == meta.STRING else "blob"
        try:
            size = src.uint(target - width, width)
        except _Missing:
            return child(target, name, FlexbuffersParsingPayload)
        if target + size + (ftype == meta.STRING) > src.size:
            raise _Bad("payload runs past the end of the data")
        if size <= parser.defer_bytes and _take(parser, src, "bytes", size):
            try:
                data = src.read(target, size)
            except _Missing:
                pass
            else:
                value = _text(data) if ftype == meta.STRING else data
                if ftype == meta.BLOB or isinstance(value, str):
                    return value
                return child(target, name, FlexbuffersParsingComplete, value=data, length=size, size=size)
        return child(target, name, FlexbuffersParsingPayload, length=size, size=size)

    except _Bad as e:
        return _invalid(node, src, slot_at, slot, ftype, width, str(e))


# ----- states -----


def _missing(node: pparse.Node, what: _Missing) -> int:
    """``node``'s data is not there: leave it unloaded and as it started.

    Under its parent's load the node just ends (so siblings parse); loaded by
    itself it raises ``EndOfDataException``.
    """
    ctx = node.ctx()
    node._value = pparse.UNLOADED_VALUE
    if ctx.kind in ("vector", "map"):
        ctx.index = 0
        ctx.key_ref_info = []
    parent = ctx.parent()
    queue = parent.ctx()._descendants if parent is not None and parent.ctx() is not None else []
    if queue and queue[0] is node:
        return pparse.ASCEND
    raise ctx.not_enough(what.length, 0, f"FlexBuffers data at buffer offset {what.offset}")


def _done(node: pparse.Node) -> int:
    node.ctx()._next_state(FlexbuffersParsingComplete)
    return pparse.ASCEND


class FlexbuffersParsingState(pparse.State):
    """Base class of FlexBuffers parser states."""


class FlexbuffersParsingRoot(FlexbuffersParsingState):
    """Root: the trailer at the end of the data, then the root value."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        src = _Source(ctx)
        try:
            tail = src.read(src.size - 2, 2) if src.size >= 3 else b""
            found = meta.root(tail, src.size)
            if found is None:
                raise pparse.UnsupportedFormatException("no FlexBuffers root trailer", offset=src.base)
            width, kind_byte, slot_at = found
            slot = src.read(slot_at, width)
            parser = ctx.parser()
            parser._budget = None
            value = _reference(node, src, slot_at, slot, kind_byte, slot_at + 1)
        except _Missing as e:
            raise ctx.not_enough(e.length, 0, f"FlexBuffers root at buffer offset {e.offset}") from None
        node._value = {"root_width": width, "root_type": kind_byte, "value": value}
        ctx._next_state(FlexbuffersParsingComplete)
        return pparse.AGAIN


class FlexbuffersParsingHeader(FlexbuffersParsingState):
    """Vector or map: its prefix (and a map's keys vector size), checked against the data."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        width, target = ctx.byte_width, ctx.target
        try:
            src = _Source(ctx)
            prefix = meta.prefix_len(ctx.ftype, width)
            try:
                head = src.read(target - prefix, prefix)
                count = meta.uint(head[-width:])
                typed_keys = ctx.ftype in meta.KEY_VECTORS
                extent = count * width + (0 if typed_keys else count)
                if target + extent > src.size:
                    raise _Bad("elements run past the end of the data")
                used = count
                if ctx.ftype == meta.MAP:
                    keys_at = target - prefix
                    keys_width = meta.uint(head[width : 2 * width])
                    if keys_width not in meta.WIDTHS:
                        raise _Bad("keys vector width is not 1, 2, 4 or 8")
                    keys = offset_target(keys_at, meta.uint(head[:width]), target, keys_width)
                    keys_count = src.uint(keys - keys_width, keys_width)
                    if keys + keys_count * keys_width > src.size:
                        raise _Bad("keys vector runs past the end of the data")
                    ctx.keys_target, ctx.keys_width, ctx.keys_count = keys, keys_width, keys_count
                    used = min(count, keys_count)
                    src.need(keys - keys_width, keys_width + keys_count * keys_width)
                src.need(target - prefix, prefix + extent)
                if not _take(ctx.parser(), src, "values", used):
                    raise _Bad("value limit (max_nodes) reached")
            except _Bad as e:
                node._value = _invalid_value(str(e), ctx.ftype, width, b"")
                ctx.kind = "invalid"
                return _done(node)
        except _Missing as e:
            return _missing(node, e)
        ctx.count = count
        node.set_length(prefix + extent)
        node._value = {} if ctx.ftype == meta.MAP else []
        ctx._next_state(FlexbuffersParsingItems)
        return pparse.AGAIN


class FlexbuffersParsingItems(FlexbuffersParsingState):
    """Vector or map: one element per step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        used = min(ctx.count, ctx.keys_count) if ctx.ftype == meta.MAP else ctx.count
        index = ctx.index
        if index >= used:
            return _done(node)
        width, target = ctx.byte_width, ctx.target
        try:
            src = _Source(ctx)
            slot_at = target + index * width
            slot = src.read(slot_at, width)
            if ctx.ftype in meta.KEY_VECTORS:
                value = _reference(node, src, slot_at, slot, meta.KEY << 2, target)
                node._value.append(value)
            else:
                kind_byte = src.read(target + ctx.count * width + index, 1)[0]
                if ctx.ftype == meta.MAP:
                    key, key_node = _key(node, src, index)
                    value = _reference(node, src, slot_at, slot, kind_byte, target)
                    _add_entry(node, key, key_node, value)
                else:
                    node._value.append(_reference(node, src, slot_at, slot, kind_byte, target))
        except _Missing as e:
            ctx._next_state(FlexbuffersParsingHeader)
            return _missing(node, e)
        ctx.index = index + 1
        return pparse.AGAIN


def _key(node: pparse.Node, src: _Source, index: int) -> Tuple[Any, pparse.Node]:
    """``(key, key node)`` of map entry ``index``.

    A bad key is an invalid node in both places, and so is a missing one (unloaded;
    loading it puts its text into the map).
    """
    ctx = node.ctx()
    width = ctx.keys_width
    slot_at = ctx.keys_target + index * width
    slot = src.read(slot_at, width)
    try:
        target = offset_target(slot_at, meta.uint(slot), ctx.keys_target, 0)
        if not _take(ctx.parser(), src, "nodes", 1):
            raise _Bad("node limit (max_nodes) reached")
        fields = {"ftype": meta.KEY, "byte_width": 1, "target": target, "index": index}
        try:
            value, raw = key_value(node, src, target)
        except _Missing:
            made = _new(node, src, target, "key", FlexbuffersParsingPayload, **fields)
            return made, made
    except _Bad as e:
        bad = _invalid(node, src, slot_at, slot, meta.KEY, 1, str(e))
        return bad, bad
    made = _new(
        node,
        src,
        target,
        "key",
        FlexbuffersParsingComplete,
        value=value,
        length=len(raw) + 1,
        size=len(raw),
        **fields,
    )
    return value, made


def _add_entry(node: pparse.Node, key: Any, key_node: pparse.Node, value: Any) -> None:
    """Put one entry into a map: a dict, or ``[key, value]`` lists once a key is not new text."""
    ctx = node.ctx()
    if isinstance(node._value, dict) and (not isinstance(key, str) or key in node._value):
        node._value = [[k, v] for k, v in node._value.items()]
    if isinstance(node._value, dict):
        node._value[key] = value
    else:
        node._value.append([key, value])
    ctx.key_ref_info.append([None if key is key_node else key, key_node])


def _key_arrived(key_node: pparse.Node, key: Any) -> None:
    """A map key that was missing has been read: put it in the map, a dict again if it can be one."""
    parent = key_node.ctx().parent()
    info = parent.ctx().key_ref_info if parent is not None and parent.ctx() is not None else []
    index = key_node.ctx().index
    if index >= len(info) or info[index][1] is not key_node:
        return
    info[index][0] = key
    if isinstance(parent._value, list):
        parent._value[index][0] = key
        keys = [k for k, _ in parent._value]
        if all(isinstance(k, str) for k in keys) and len(set(keys)) == len(keys):
            parent._value = {k: v for k, v in parent._value}


class FlexbuffersParsingTyped(FlexbuffersParsingState):
    """Typed vector of scalars: all elements in one step."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        width, target = ctx.byte_width, ctx.target
        element, fixed = meta.typed_vector(ctx.ftype)
        try:
            src = _Source(ctx)
            prefix = meta.prefix_len(ctx.ftype, width)
            count = fixed if fixed is not None else src.uint(target - prefix, width)
            size = count * width
            if target + size > src.size:
                node._value = _invalid_value("elements run past the end of the data", ctx.ftype, width, b"")
                ctx.kind = "invalid"
                return _done(node)
            ctx.count, ctx.size = count, size
            data = src.read(target, size)
        except _Missing as e:
            return _missing(node, e)
        node.set_length(prefix + size)
        node._value = meta.scalars(element, width, data)
        return _done(node)


class FlexbuffersParsingPayload(FlexbuffersParsingState):
    """Leaf over a string, blob, key or indirect scalar that was not read by its parent."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        width, target = ctx.byte_width, ctx.target
        try:
            src = _Source(ctx)
            if ctx.kind == "indirect":
                length = size = width
                value = meta.scalar(meta.INDIRECT[ctx.ftype], src.read(target, width))
            elif ctx.kind == "key":
                try:
                    raw = src.key(target)
                except _Bad as e:
                    node._value = _invalid_value(str(e), ctx.ftype, width, b"")
                    ctx.kind = "invalid"
                    return _done(node)
                size, length, value = len(raw), len(raw) + 1, _text(raw)
            else:
                size = ctx.size if ctx.size >= 0 else src.uint(target - width, width)
                if target + size > src.size:
                    node._value = _invalid_value("payload runs past the end of the data", ctx.ftype, width, b"")
                    ctx.kind = "invalid"
                    return _done(node)
                length = size
                data = src.read(target, size)
                value = _text(data) if ctx.kind == "string" else data
        except _Missing as e:
            return _missing(node, e)
        ctx.size = size
        node.set_length(length)
        node._value = value
        if ctx.kind == "key":
            _key_arrived(node, value)
        return _done(node)


class FlexbuffersParsingComplete(FlexbuffersParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""
