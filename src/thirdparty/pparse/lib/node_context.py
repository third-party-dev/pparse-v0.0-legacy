"""NodeContext — per-node parser state machine and parser bookkeeping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Type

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


def reader_bounds(reader: Reader) -> Tuple[str, int, int]:
    """Return ``(kind, start, length)`` describing a reader's window (cursor: ``start``/``length`` unused)."""
    if isinstance(reader, Range):
        return ("range", reader.start(), reader.length())
    return ("cursor", reader.tell(), -1)


def make_reader(data: Any, bounds: Tuple[str, int, int], pos: int) -> Reader:
    """Rebuild a reader over ``data`` from ``reader_bounds`` output, positioned at ``pos``."""
    from .reader import Cursor

    kind, start, length = bounds
    if kind == "range":
        reader: Reader = Range(data.open(start), length)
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
            reader["length"] = self._reader.length()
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
        return self._reader.peek(*args, **kwargs)


    def read(self, *args: Any, **kwargs: Any) -> bytes:
        """Forward a read call to the internal reader.

        Args:
            *args: Positional arguments forwarded to ``Reader.read``.
            **kwargs: Keyword arguments forwarded to ``Reader.read``.

        Returns:
            Bytes read by the underlying ``Reader.read``.
        """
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
