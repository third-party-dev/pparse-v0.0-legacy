"""NodeContext — per-node parser state machine and parser bookkeeping."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

from .constants import AGAIN
from .exceptions import EndOfDataException, UnsupportedFormatException
from .memory import LARGE_READ, admit
from .reader import (
    Reader,
    Range,
)

if TYPE_CHECKING:
    from .node import Node
    from .parser import Parser


# Attributes NodeContext manages itself. They are summarized by
# NodeContext._xml_base_fields() rather than declared in XML_FIELDS.
BASE_CONTEXT_ATTRS: Tuple[str, ...] = (
    "_reader",
    "_state_stack",
    "_parent",
    "_start",
    "_end",
    "_parser",
    "_descendants",
    "_field_start",
    "_init_snapshot",
    "_done",
    "_step_result",
    "_required",
)


def _shallow_copy(value: Any) -> Any:
    """Copy mutable containers one level deep so a snapshot is not changed by later parsing."""
    import io
    from collections import OrderedDict

    t = type(value)
    if t in (list, dict, set, OrderedDict, bytearray):
        return t(value)
    if t is io.BytesIO:
        return io.BytesIO(value.getvalue())
    return value


class InitSnapshot:
    """The state a node's context had when the node first started loading.

    Restoring it (``NodeContext._restart``) re-parses the node from scratch:
    after ``Node.unload()``, or after an XML import that left the node unloaded.

    Attributes:
        pos: Context reader position.
        start, end, field_start: Context bookkeeping offsets.
        states: State stack (bottom to top) as ``(state_class, fields)``.
        fields: Declared parser-specific context fields (raw, not ref-encoded).
        value: The node's initial value (``UNLOADED_VALUE`` or an empty container).
    """

    __slots__ = ("pos", "start", "end", "field_start", "states", "fields", "value", "reader", "node_reader")


    def __init__(
        self,
        pos: int,
        start: int,
        end: Optional[int],
        field_start: Optional[int],
        states: List[Tuple[type, Dict[str, Any]]],
        fields: Dict[str, Any],
        value: Any,
        reader: Optional[Tuple[str, int, int]] = None,
        node_reader: Optional[Tuple[str, int, int]] = None,
    ) -> None:
        self.pos = pos
        self.start = start
        self.end = end
        self.field_start = field_start
        self.states = states
        self.fields = fields
        self.value = value
        # Reader bounds at load start, as (kind, start, length): the context's reader
        # and the node's reader (parsers may narrow the node reader with set_length()).
        self.reader = reader
        self.node_reader = node_reader


def reader_bounds(reader: Reader) -> Tuple[str, int, Optional[int]]:
    """Return ``(kind, start, length)`` describing a reader's window.

    For a cursor ``start``/``length`` are unused. ``length`` is ``None`` for an
    open-ended range whose length is pending.
    """
    if isinstance(reader, Range):
        return ("range", reader.start(), reader.final_length())
    return ("cursor", reader.tell(), -1)


def make_reader(data: Any, bounds: Tuple[str, int, Optional[int]], pos: int) -> Reader:
    """Rebuild a reader over ``data`` from ``reader_bounds`` output, positioned at ``pos``."""
    from .reader import Cursor

    kind, start, length = bounds
    if kind == "range":
        reader: Reader = Range(data.open(start), length) if length is not None else Range.open_ended(data.open(start))
        reader.seek(pos)
        return reader
    return Cursor(data, pos)


def _collect_xml_fields(cls: type, attr: str = "XML_FIELDS") -> Tuple[str, ...]:
    """Collect names declared in ``attr`` across ``cls``'s MRO (base classes first, no duplicates)."""
    names: List[str] = []
    for klass in reversed(cls.__mro__):
        for name in klass.__dict__.get(attr, ()):
            if name not in names:
                names.append(name)
    return tuple(names)


# ----- Parser state objects -----
#
# Parser states are plain classes (one base class per parser). A state that keeps
# instance attributes declares them in a class-level ``XML_FIELDS`` tuple. A state
# that cannot be serialized (e.g. it holds a live zlib object) sets
# ``xml_resumable = False``, names its restart point in ``xml_restart_state`` and
# lists the attributes it deliberately does not save in ``XML_TRANSIENT``.
def state_xml_field_names(state_cls: type) -> Tuple[str, ...]:
    """Return the declared ``XML_FIELDS`` of a parser state class (including inherited ones)."""
    return _collect_xml_fields(state_cls)


def state_xml_fields(state: Any) -> Dict[str, Any]:
    """Return ``{name: value}`` for a state instance's declared fields."""
    return {name: getattr(state, name) for name in state_xml_field_names(type(state)) if hasattr(state, name)}


def state_xml_restore(state: Any, fields: Dict[str, Any]) -> None:
    """Restore declared fields onto a state instance.

    Raises:
        KeyError: If ``fields`` names an undeclared attribute.
    """
    declared = state_xml_field_names(type(state))
    for name, value in fields.items():
        if name not in declared:
            raise KeyError(f"{type(state).__name__} has no declared field {name!r}")
        setattr(state, name, value)


def state_undeclared_fields(state: Any) -> List[str]:
    """Return instance attributes of ``state`` not declared in ``XML_FIELDS`` or ``XML_TRANSIENT``."""
    if not hasattr(state, "__dict__"):
        return []
    declared = set(state_xml_field_names(type(state))) | set(_collect_xml_fields(type(state), "XML_TRANSIENT"))
    return sorted(set(vars(state)) - declared)


def state_is_resumable(state: Any) -> bool:
    """Return whether a state can be serialized as-is (``xml_resumable``, default ``True``)."""
    return bool(getattr(type(state), "xml_resumable", True))


class NodeContext:
    """Holds the parser state and reader position associated with a single ``Node``.

    ``NodeContext`` is the glue between a ``Node`` and its ``Parser``.  It
    owns the parser's state stack for the node and provides pass-through
    reader methods so that parser state objects do not need a direct
    reference to the underlying ``Reader``. It's also an all in one reference
    to cut once parsing is complete and we need to restore memory.

    Args:
        parent: The parent ``Node``, or ``None`` for the root.
        reader: The ``Reader`` positioned at the start of this node's data.
        parser: The ``Parser`` responsible for interpreting this node.
    """

    # Parser-specific attributes a subclass keeps, by name. Every attribute set on a
    # context (outside BASE_CONTEXT_ATTRS) must be listed here; see _xml_undeclared().
    XML_FIELDS: Tuple[str, ...] = ()
    # Declared fields holding shared schema objects: kept by reference (never copied).
    SCHEMA_FIELDS: Tuple[str, ...] = ()


    def __init__(self, parent: Optional[Node], reader: Reader, parser: Parser) -> None:
        self._reader = reader.dup()
        self._reader.seek(reader.tell())
        self._state_stack: List[Any] = []
        self._parent = parent  # Parent Node (None for root)
        self._start = self.tell()
        self._end: Optional[int] = None
        self._parser = parser
        # When doing a recursive parse, list of descendent references.
        self._descendants: List[Node] = []
        self._field_start: Optional[int] = None
        # Set on the first Node.load() (see _capture_init) and by XML import.
        self._init_snapshot: Optional[InitSnapshot] = None
        # True once the node finished loading (cleared on restart).
        self._done: bool = False
        # What this node's last state step returned and Node.load() has not acted on
        # yet (AGAIN when there is nothing pending). It outlives a load() that stopped
        # for more data, and is saved with resume fidelity.
        self._step_result: int = AGAIN
        # True when the node that queued this one cannot go on until it is complete:
        # Node.load() then loads it whatever a RecursionControl says (see queue()).
        self._required: bool = False


    # ----- Initial snapshot / restart (Plan 2 §7) -----
    def _capture_init(self, node: Node) -> None:
        """Record the current (initial) state so the node can be re-parsed later."""
        self._init_snapshot = InitSnapshot(
            pos=self.tell(),
            start=self._start,
            end=self._end,
            field_start=self._field_start,
            states=[
                (type(s), {k: _shallow_copy(v) for k, v in state_xml_fields(s).items()}) for s in self._state_stack
            ],
            fields={
                name: self._copy_field(name, getattr(self, name))
                for name in self.xml_field_names()
                if hasattr(self, name)
            },
            value=_shallow_copy(node._value),
            reader=reader_bounds(self._reader),
            node_reader=reader_bounds(node._reader),
        )


    def _copy_field(self, name: str, value: Any) -> Any:
        return value if name in self.SCHEMA_FIELDS else _shallow_copy(value)


    def _current_as_init(self, node: Node) -> InitSnapshot:
        """Return a snapshot of the current state (used for nodes that never started loading)."""
        saved = self._init_snapshot
        self._capture_init(node)
        snap, self._init_snapshot = self._init_snapshot, saved
        assert snap is not None
        return snap


    def _restart(self, node: Node) -> None:
        """Reset this context (and ``node``'s value) to the initial snapshot.

        Raises:
            ValueError: If there is no snapshot.
        """
        snap = self._init_snapshot
        if snap is None:
            raise ValueError("no initial snapshot to restart from")
        data = self._reader.data()
        if snap.reader is not None:
            self._reader = make_reader(data, snap.reader, snap.pos)
        else:
            self._reader.seek(snap.pos)
        if snap.node_reader is not None:
            node._reader = make_reader(data, snap.node_reader, snap.start)
        self._start = snap.start
        self._end = snap.end
        self._field_start = snap.field_start
        self._state_stack = []
        for cls, fields in snap.states:
            state = cls()
            state_xml_restore(state, {k: _shallow_copy(v) for k, v in fields.items()})
            self._state_stack.append(state)
        for name, value in snap.fields.items():
            setattr(self, name, self._copy_field(name, value))
        self._descendants = []
        self._done = False
        self._step_result = AGAIN
        node._value = _shallow_copy(snap.value)


    # ----- Declared state (Plan 1 §6.1) -----
    @classmethod
    def xml_field_names(cls) -> Tuple[str, ...]:
        """Return the parser-specific field names declared by this context class and its bases."""
        return _collect_xml_fields(cls)


    def _xml_encode_field(self, name: str, value: Any) -> Any:
        """Convert a field value into plain form (override to turn schema objects into refs)."""
        return value


    def _xml_decode_field(self, name: str, value: Any) -> Any:
        """Inverse of ``_xml_encode_field`` (override to resolve schema refs)."""
        return value


    def _xml_fields(self) -> Dict[str, Any]:
        """Return the declared parser-specific fields as plain values.

        Fields that were never set are omitted.

        Returns:
            ``{name: plain_value}`` for each declared attribute present on ``self``.
        """
        return {
            name: self._xml_encode_field(name, getattr(self, name))
            for name in self.xml_field_names()
            if hasattr(self, name)
        }


    def _xml_restore(self, fields: Dict[str, Any]) -> None:
        """Restore declared parser-specific fields produced by ``_xml_fields``.

        Args:
            fields: ``{name: plain_value}`` mapping.

        Raises:
            KeyError: If ``fields`` names an undeclared attribute.
        """
        declared = self.xml_field_names()
        for name, value in fields.items():
            if name not in declared:
                raise KeyError(f"{type(self).__name__} has no declared field {name!r}")
            setattr(self, name, self._xml_decode_field(name, value))


    def _xml_base_fields(self) -> Dict[str, Any]:
        """Return the state every context has, in plain form.

        Returns:
            A mapping with the reader position and bounds, node start/end,
            field start, the state stack (bottom to top, each as
            ``(class_name, fields)``) and the pending descendant nodes.
        """
        reader: Dict[str, Any] = {"kind": "range" if isinstance(self._reader, Range) else "cursor"}
        if isinstance(self._reader, Range):
            reader["start"] = self._reader.start()
            reader["length"] = self._reader.final_length()
        return {
            "pos": self.tell(),
            "reader": reader,
            "start": self._start,
            "end": self._end,
            "field_start": self._field_start,
            "states": [(type(s).__name__, state_xml_fields(s)) for s in self._state_stack],
            "descendants": list(self._descendants),
        }


    def _xml_undeclared(self) -> List[str]:
        """Return attributes set on this context that are neither base attributes nor declared.

        Used by tests and the audit walker to catch fields that serialization would drop.
        """
        return sorted(set(vars(self)) - set(BASE_CONTEXT_ATTRS) - set(self.xml_field_names()))


    def queue(self, child: Node, required: bool = False) -> Node:
        """Queue ``child`` so ``Node.load`` loads it after the current state step returns.

        ``child`` must have been created with this context's node as its parent.

        Args:
            child: The node to queue.
            required: This node's parse cannot go on correctly until ``child`` is
                complete: a later state reads it, or the next byte of this node is only
                known once ``child`` has been parsed. ``Node.load`` then loads ``child``
                whatever a ``RecursionControl`` says. Leave it ``False`` for a child the
                parse can do without (its position does not depend on parsing it and no
                state reads it); a depth limit may then leave it for later.

        Returns:
            ``child``.
        """
        if required:
            child.ctx()._required = True
        self._descendants.append(child)
        return child


    def parent(self) -> Optional[Node]:
        """Return the parent node of this context's node.

        Returns:
            The parent ``Node``, or ``None`` if this is the root node.
        """
        return self._parent


    def parent_ctx(self) -> Optional[NodeContext]:
        """Return the ``NodeContext`` of the parent node.

        Returns:
            The parent's ``NodeContext``, or ``None`` if there is no parent.
        """
        if self._parent:
            return self._parent.ctx()
        return None


    def reader(self) -> Reader:
        """Return an independent copy of the internal reader.

        Returns:
            A duplicated ``Reader`` at the current read position.
        """
        return self._reader.dup()


    def parser(self) -> Parser:
        """Return the parser associated with this context.

        Returns:
            The ``Parser`` instance for this node.
        """
        return self._parser


    def _init_state(self, state: Type[Any]) -> None:
        """Replace the entire state stack with a single initial state.

        Args:
            state: A state class (not an instance) to instantiate and push.
        """
        self._state_stack = [state()]


    def _init_states(self, states: List[Type[Any]]) -> None:
        """Replace the entire state stack with a sequence of initial states.

        States are provided in execution order; the first state in the list
        will be on top of the stack (processed first).

        Args:
            states: A list of state classes to instantiate.
        """
        self._state_stack = [s() for s in reversed(states)]


    def _next_state(self, state: Type[Any]) -> None:
        """Replace the top-of-stack state with a new state.

        If the stack is empty the new state is appended instead.

        Args:
            state: A state class (not an instance) to instantiate.
        """
        # replace last state in stack
        # instantiate on insert so we can reuse members in state
        ## NEW WAY: self._state_stack[-1] = state()

        # TODO: Snippet to fix legacy code for now.
        # TODO: I'd prefer _init_state to eliminate condition.
        if self._state_stack:
            self._state_stack[-1] = state()
        else:
            self._state_stack.append(state())


    def _next_states(self, states: List[Type[Any]]) -> None:
        """Replace the top-of-stack state with a sequence of new states.

        Equivalent to popping the current top and pushing ``states`` in
        execution order.

        Args:
            states: A list of state classes to instantiate and push.
        """
        # _state_stack = [a, b, c]; _next_states([e, f, g]); _state_stack => [a, b, e, f, g]
        # extend state_stack with given states while removing the last element
        self._state_stack[-1:] = [s() for s in reversed(states)]


    # # push multiple states without removing current state
    # def _push_states(self, states):
    #     # instantiate on insert so we can reuse members in state
    #     self._state_stack.extend([s() for s in reversed(states)])
    def state(self) -> Any:
        """Return the current (top-of-stack) state instance.

        Returns:
            The active parser state object.
        """
        # retrieve state instance
        return self._state_stack[-1]


    # caller expected to check _state_stack length too.
    def _pop_state(self) -> Any:
        """Remove and return the top-of-stack state.

        The last remaining state can never be popped; use ``state()`` instead.

        Returns:
            The popped state instance.

        Raises:
            Exception: If the stack has only one element or is empty.
        """
        if len(self._state_stack) > 1:
            # retrieve state instance
            return self._state_stack.pop()
        if len(self._state_stack) <= 0:
            raise Exception("Attempting to pop empty state stack.")
        # If caller intended to use last state, use state() method.
        raise Exception("Attempting to pop last state.")


    def set_remaining(self, length: int) -> None:
        """Record the end of this node as ``current_position + length``.

        Args:
            length: Number of bytes remaining in the node from the current position.
        """
        self._end = self.tell() + length


    def mark_end(self, node: Node) -> None:
        """Record the current position as the end of the node and update its length.

        Args:
            node: The ``Node`` whose length should be set based on the bytes consumed.
        """
        self._end = self.tell()
        node.set_length(self._end - self._start)


    def finish(self, node: Node, advance_parent: bool = True) -> None:
        """Finish a child node: mark its end here and move the parent past it.

        Sets the node's length to the bytes consumed (``mark_end``) and, when
        ``advance_parent``, seeks the parent's context to this node's end so the
        parent continues after it. A root node (no parent) is left unchanged:
        its window stays the extraction's. Parsers needing more (e.g. zip data
        descriptors) call this and then do their extra work.

        Args:
            node: The node this context belongs to.
            advance_parent: Whether to move the parent's position.
        """
        parent = self._parent
        if parent is None:
            return
        self.mark_end(node)
        if advance_parent and parent._ctx is not None:
            parent._ctx.seek(self._end)


    def mark_field_start(self) -> None:
        """Record the current read position as the start of the next field."""
        self._field_start = self.tell()


    def field_start(self) -> Optional[int]:
        """Return the byte offset recorded by the most recent ``mark_field_start`` call.

        Returns:
            The saved field-start byte offset.
        """
        return self._field_start


    def dup(self) -> Reader:
        """Return an independent copy of the internal reader.

        Returns:
            A duplicated ``Reader`` at the current read position.
        """
        return self._reader.dup()


    def tell(self) -> int:
        """Return the current byte offset of the internal reader.

        Returns:
            The current read position.
        """
        return self._reader.tell()


    def seek(self, *args: Any, **kwargs: Any) -> Any:
        """Forward a seek call to the internal reader.

        Args:
            *args: Positional arguments forwarded to ``Reader.seek``.
            **kwargs: Keyword arguments forwarded to ``Reader.seek``.

        Returns:
            Whatever the underlying ``Reader.seek`` returns.
        """
        return self._reader.seek(*args, **kwargs)


    def skip(self, *args: Any, **kwargs: Any) -> Any:
        """Forward a skip call to the internal reader.

        Args:
            *args: Positional arguments forwarded to ``Reader.skip``.
            **kwargs: Keyword arguments forwarded to ``Reader.skip``.

        Returns:
            Whatever the underlying ``Reader.skip`` returns.
        """
        return self._reader.skip(*args, **kwargs)


    def peek(self, *args: Any, **kwargs: Any) -> bytes:
        """Forward a peek call to the internal reader.

        Args:
            *args: Positional arguments forwarded to ``Reader.peek``.
            **kwargs: Keyword arguments forwarded to ``Reader.peek``.

        Returns:
            Bytes read by the underlying ``Reader.peek``.
        """
        if args and isinstance(args[0], int) and args[0] >= LARGE_READ:
            admit(args[0], "peek")
        return self._reader.peek(*args, **kwargs)


    def read(self, *args: Any, **kwargs: Any) -> bytes:
        """Forward a read call to the internal reader.

        Args:
            *args: Positional arguments forwarded to ``Reader.read``.
            **kwargs: Keyword arguments forwarded to ``Reader.read``.

        Returns:
            Bytes read by the underlying ``Reader.read``.
        """
        if args and isinstance(args[0], int) and args[0] >= LARGE_READ:
            admit(args[0], "read")
        return self._reader.read(*args, **kwargs)


    def left(self) -> int:
        """Return bytes remaining between the current position and the range end.

        The internal reader must be a ``Range`` for this to work.

        Returns:
            Number of bytes remaining in the range.

        Raises:
            Exception: If the internal reader is not a ``Range``.
        """
        if not isinstance(self._reader, Range):
            raise Exception("Reader must be range to use left()")
        return self._reader.left()

    # ----- Binary read helpers (consistency plan phase 1 §1) -----
    #
    # Every helper raises EndOfDataException *before* moving the position, so a
    # state that hits the end of the available data can simply run again later
    # (resume-safe). Multi-byte integers default to little-endian ("<").

    _INT_FORMATS = {
        "u8": "B",
        "i8": "b",
        "u16": "H",
        "i16": "h",
        "u32": "I",
        "i32": "i",
        "u64": "Q",
        "i64": "q",
    }


    def not_enough(self, needed: int, available: int, what: str = "", unit: str = "bytes") -> EndOfDataException:
        """Build the standard ``EndOfDataException`` for a short read at the current position.

        Use it as ``raise ctx.not_enough(...)`` for checks the helpers below can't express
        (e.g. a token that turns out to need more bytes than the window peeked).
        """
        subject = what or "data"
        return EndOfDataException(
            f"Not enough data to parse {subject} (need {needed} {unit} at offset {self.tell()}, have {available})",
            offset=self.tell(),
            needed=needed,
            available=available,
        )


    def in_hole(self, offset: int, length: int) -> bool:
        """Whether any of the ``length`` data bytes at ``offset`` is in a hole of a sparse file.

        ``offset`` is a position in this context's data (as ``tell()``). A hole is
        missing data: it reads as zeros but was never stored.
        """
        data = self._reader.data()
        end = offset + length
        while offset < end:
            found = data.data_extent(offset)
            if found is None or found[1] <= offset:
                return True
            offset = found[1]
        return False


    def peek_exact(self, n: int, what: str = "") -> bytes:
        """Return exactly ``n`` bytes at the current position without moving.

        Args:
            n: Number of bytes.
            what: Optional description used in the error message.

        Raises:
            EndOfDataException: If fewer than ``n`` bytes are available.
        """
        admit(n, what or "read")
        data = self._reader.peek(n)
        if len(data) < n:
            raise self.not_enough(n, len(data), what)
        return data


    def peek_at_least(self, minimum: int, window: int, what: str = "") -> bytes:
        """Peek up to ``window`` bytes, requiring at least ``minimum`` of them.

        For scanners that look at a window of data (text formats, varints, delimiters).

        Raises:
            EndOfDataException: If fewer than ``minimum`` bytes are available.
        """
        data = self._reader.peek(window)
        if len(data) < minimum:
            raise self.not_enough(minimum, len(data), what)
        return data


    def read_exact(self, n: int, what: str = "") -> bytes:
        """Return exactly ``n`` bytes and move past them (nothing moves on a short read)."""
        data = self.peek_exact(n, what)
        self._reader.skip(n)
        return data


    def peek_unpack(self, fmt: str, what: str = "") -> Tuple[Any, ...]:
        """``struct.unpack(fmt, ...)`` at the current position without moving."""
        return struct.unpack(fmt, self.peek_exact(struct.calcsize(fmt), what or fmt))


    def unpack(self, fmt: str, what: str = "") -> Tuple[Any, ...]:
        """``struct.unpack(fmt, ...)`` at the current position, then move past the bytes read."""
        return struct.unpack(fmt, self.read_exact(struct.calcsize(fmt), what or fmt))


    def _int_fmt(self, kind: str, byteorder: str) -> str:
        if byteorder not in ("<", ">"):
            raise ValueError("byteorder must be '<' or '>'")
        return byteorder + self._INT_FORMATS[kind]


    def read_int(self, kind: str, byteorder: str = "<") -> int:
        """Read an integer: ``kind`` is one of u8/i8/u16/i16/u32/i32/u64/i64."""
        return self.unpack(self._int_fmt(kind, byteorder), kind)[0]


    def peek_int(self, kind: str, byteorder: str = "<") -> int:
        """Peek an integer (see ``read_int``)."""
        return self.peek_unpack(self._int_fmt(kind, byteorder), kind)[0]


    def read_u8(self) -> int:
        return self.read_int("u8")


    def read_u16(self, byteorder: str = "<") -> int:
        return self.read_int("u16", byteorder)


    def read_u32(self, byteorder: str = "<") -> int:
        return self.read_int("u32", byteorder)


    def read_u64(self, byteorder: str = "<") -> int:
        return self.read_int("u64", byteorder)


    def read_i8(self) -> int:
        return self.read_int("i8")


    def read_i16(self, byteorder: str = "<") -> int:
        return self.read_int("i16", byteorder)


    def read_i32(self, byteorder: str = "<") -> int:
        return self.read_int("i32", byteorder)


    def read_i64(self, byteorder: str = "<") -> int:
        return self.read_int("i64", byteorder)


    def peek_varint(self, max_bytes: int = 10) -> Tuple[int, int]:
        """Peek an unsigned LEB128 varint (protobuf style).

        Returns:
            ``(value, size_in_bytes)``.

        Raises:
            EndOfDataException: If the data ends before the varint does.
            UnsupportedFormatException: If no terminating byte is found within ``max_bytes``.
        """
        data = self._reader.peek(max_bytes)
        value = 0
        for i, byte in enumerate(data):
            value |= (byte & 0x7F) << (7 * i)
            if not byte & 0x80:
                return value, i + 1
        if len(data) < max_bytes:
            raise self.not_enough(len(data) + 1, len(data), "varint")
        raise UnsupportedFormatException(f"Varint longer than {max_bytes} bytes at offset {self.tell()}")


    def read_varint(self, max_bytes: int = 10) -> int:
        """Read an unsigned LEB128 varint and move past it (see ``peek_varint``)."""
        value, size = self.peek_varint(max_bytes)
        self._reader.skip(size)
        return value


    def _find(self, delim: bytes, max_len: Optional[int], what: str) -> int:
        """Return the length of the data up to (not including) ``delim``."""
        limit = max_len
        if limit is None and isinstance(self._reader, Range) and not self._reader.is_pending():
            limit = self._reader.left()
        window = 256
        while True:
            want = window if limit is None else min(window, limit + len(delim))
            data = self._reader.peek(want)
            idx = data.find(delim)
            if idx != -1 and (limit is None or idx <= limit):
                return idx
            if limit is not None and len(data) >= limit + len(delim):
                raise UnsupportedFormatException(
                    f"No {delim!r} within {limit} bytes for {what} at offset {self.tell()}"
                )
            if len(data) < want:
                raise self.not_enough(len(data) + len(delim), len(data), what)
            window *= 4


    def read_until(self, delim: bytes, max_len: Optional[int] = None, include: bool = True) -> bytes:
        """Read up to and including ``delim`` and move past it.

        Args:
            delim: Delimiter bytes (e.g. ``b"\\n"``).
            max_len: Maximum number of bytes before the delimiter (default: the
                end of the context's range, or unbounded for a cursor).
            include: Whether the returned bytes include the delimiter.

        Raises:
            EndOfDataException: If the data ends before ``delim``.
            UnsupportedFormatException: If ``delim`` is not found within ``max_len``.
        """
        idx = self._find(delim, max_len, f"{delim!r}-terminated data")
        data = self._reader.peek(idx + len(delim))
        self._reader.skip(idx + len(delim))
        return data if include else data[:idx]


    def read_cstring(self, max_len: Optional[int] = None, encoding: Optional[str] = None) -> Any:
        """Read a NUL-terminated string (NUL consumed, not returned); decode when ``encoding`` is given."""
        raw = self.read_until(b"\0", max_len=max_len, include=False)
        return raw.decode(encoding) if encoding else raw
