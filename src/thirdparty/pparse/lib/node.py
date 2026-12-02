"""Node — the core data unit of the pparse parse-tree."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Type
from .reader import Reader, Range
from .constants import AGAIN, NEXT
from .exceptions import (
    EndOfNodeException,
    EndOfDataException,
    UnsupportedFormatException,
)
from .node_context import NodeContext
from .state import VALID_RESULTS

# TODO: Dumper should not be using thirdparty.pparse.lib if called here.
from thirdparty.pparse.dump import Dumper

if TYPE_CHECKING:
    from .parser import Parser


class UnloadedValue:
    """Sentinel object used as the default value of a ``Node`` before it is parsed.

    A single module-level instance ``UNLOADED_VALUE`` is used everywhere.
    """


    def __repr__(self) -> str:
        return "<UNLOADED_VALUE />"


UNLOADED_VALUE = UnloadedValue()


class RecursionControl:
    """Configurable guard that limits how deeply ``Node.load`` recurses.

    ``RecursionControl`` is passed to ``Node.load`` to give callers
    fine-grained control over which parts of the parse tree are eagerly
    expanded.  At each node, ``stopped`` is called to decide whether
    recursion should halt.

    Args:
        min_depth: Nodes at depths below this value are always loaded,
            ignoring ``max_depth`` and the callback.
        max_depth: Nodes at depths above this value are never loaded.
        callback: An optional callable that receives a ``Node`` and returns
            ``True`` to stop recursion at that node.  Only called when
            ``min_depth <= cur_depth <= max_depth``.
    """

    MAX_DEPTH = 9223372036854775807


    def __init__(
        self, min_depth: int = 0, max_depth: int = MAX_DEPTH, callback: Optional[Callable[[Node], bool]] = None
    ) -> None:
        self.cur_depth = 0

        self.max_seen_depth = 0

        self.min_depth = min_depth
        self.max_depth = max_depth
        self.cb = callback


    def stopped(self, node: Node) -> bool:
        """Return whether recursion should halt at ``node``.

        Args:
            node: The ``Node`` that is about to be loaded.

        Returns:
            ``True`` if loading ``node`` should be skipped, ``False`` if it
            should proceed.  Returns ``None`` (falsy) when depth is within
            the min/max window and no callback is configured.
        """
        if self.cur_depth < self.min_depth:
            return False
        if self.cur_depth > self.max_depth:
            return True

        if self.cb is not None:
            return self.cb(node)


    def increase_depth(self, amount: int = 1) -> None:
        """Increment the current recursion depth and update the high-water mark.

        Args:
            amount: Number of levels to increase by.
        """
        self.cur_depth += amount
        if self.cur_depth > self.max_seen_depth:
            self.max_seen_depth = self.cur_depth


    def decrease_depth(self, amount: int = 1) -> None:
        """Decrement the current recursion depth.

        Args:
            amount: Number of levels to decrease by.
        """
        self.cur_depth -= amount


    def current_depth(self) -> int:
        """Return the current recursion depth.

        Returns:
            The number of ``load`` calls currently on the call stack.
        """
        return self.cur_depth


    def deepest_depth(self) -> int:
        """Return the maximum recursion depth seen since this instance was created.

        Returns:
            The high-water mark for recursion depth.
        """
        return self.max_seen_depth


'''
    NEW PLAN:
    - phase 1: ctx is always loaded and node always UNLOADED until parent says otherwise
    - phase 2: ctx can be archived and unloaded (optionally cleared archive)
               root node always has ctx
    - phase 3: ability to replay from root to re-acquire ctx

    Things To Work Out:
    - we can prefer to not parse until referenced by using .value, but if we want to 
      intentionally pre-parse everything, we need a load(recursive=True) or something.
    - with new plan, we should have generic node for 99% of cases. NodeContext is the parser
      specific class going forward. (maybe a generic self._attrs:dict required at node level)
'''


class Node:
    """A single node in the pparse parse-tree.

    A ``Node`` represents a region of binary data that a ``Parser`` knows about
    and _possibly_ how to interpret.  Its ``_value`` starts as ``UNLOADED_VALUE`` and is
    populated lazily on first access via the ``value`` property, which
    triggers ``load()``.

    Each node owns a ``NodeContext`` that carries the parser's state machine (for the Node)
    and a ``Reader`` positioned at the start of the node's data offset.

    Args:
        reader: A ``Reader`` positioned at the start of this node's data.
        parser: The ``Parser`` responsible for interpreting this node.
        default_value: Initial value; defaults to ``UNLOADED_VALUE`` so that
            the node is parsed lazily on first access.
        parent: The parent ``Node``, or ``None`` for the root.
        ctx_class: An optional ``NodeContext`` subclass to instantiate instead
            of the default ``NodeContext``.
        ctx_args: Extra keyword arguments forwarded to ``ctx_class``.
    """


    def __init__(
        self,
        reader: Reader,
        parser: Parser,
        default_value: Any = UNLOADED_VALUE,
        parent: Optional[Node] = None,
        ctx_class: Optional[Type[NodeContext]] = None,
        ctx_args: Dict[str, Any] = {},
    ) -> None:

        # Reference to the start of data for parsing node.
        self._reader = reader.dup()

        '''
            weird situation here where I don't want to double bind Node and 
            NodeContext, but they are indirectly double bound by NodeContext
            knowing parent of node. This is intentional so that we can throw
            away unnecessary references to parents later.
        '''

        # Reference to the parser in context of node.
        if not ctx_class:
            self._ctx = NodeContext(parent, reader.dup(), parser)
        else:
            self._ctx = ctx_class(parent, reader.dup(), parser, **ctx_args)

        # Reference to the value(s) of node (e.g. dict, list, scalars, or Node)
        self._value = default_value


    @classmethod
    def synthetic(
        cls,
        reader: Reader,
        value: Any,
        length: Optional[int] = None,
    ) -> Node:
        """Create a complete node that has no ``NodeContext`` and cannot be re-parsed on its own.

        Synthetic nodes model objects a parser *derives* while parsing an
        ancestor (e.g. a pickle ``REDUCE`` call built by the pickle VM). Their
        value is set at creation and their reader covers the bytes that
        produced them, so ``tell()`` points at the source bytes.

        Args:
            reader: A reader positioned at the start of the producing bytes.
            value: The node's (already final) value.
            length: Number of producing bytes, if known (can be set later
                with ``set_length``).

        Returns:
            The new node (an instance of ``cls``).
        """
        node = cls.__new__(cls)
        node._reader = reader.dup() if length is None else Range(reader.dup(), length)
        node._ctx = None
        node._value = value
        return node


    def is_loaded(self) -> bool:
        """Whether the node currently holds a value (not ``UNLOADED_VALUE``)."""
        return self._value is not UNLOADED_VALUE


    def can_reparse(self) -> bool:
        """Whether ``unload()`` is safe: the node can rebuild its value from its initial snapshot."""
        return self._ctx is not None and self._ctx._init_snapshot is not None


    def is_complete(self) -> bool:
        """Whether the node finished loading (complete, or has no context left to run)."""
        return self._ctx is None or self._ctx._done


    def child_nodes(self) -> List[Node]:
        """The nodes referenced directly by this node's (loaded) value, in order, without duplicates."""
        out: List[Node] = []
        seen = set()
        stack = [self._value]
        while stack:
            v = stack.pop()
            if isinstance(v, Node):
                if id(v) not in seen:
                    seen.add(id(v))
                    out.append(v)
                continue
            if id(v) in seen:
                continue
            seen.add(id(v))
            if isinstance(v, dict):
                stack.extend(reversed(list(v.values())))
            elif isinstance(v, (list, tuple, set, frozenset)):
                stack.extend(reversed(list(v)))
        return out


    def is_synthetic(self) -> bool:
        """Return whether this node has no context (synthetic or context cleared)."""
        return self._ctx is None


    @property
    def value(self) -> Any:
        """Return the parsed value, triggering ``load()`` if not yet parsed.

        Returns:
            The node's parsed value (dict, list, scalar, or nested ``Node``).
        """
        if self._value is UNLOADED_VALUE:
            # breakpoint()
            self.load()
        return self._value


    def ctx(self) -> NodeContext:
        """Return the ``NodeContext`` for this node.

        Returns:
            The ``NodeContext`` holding the parser state for this node.
        """
        return self._ctx


    def clear_ctx(self) -> Node:
        """Release the ``NodeContext`` to free memory.

        Should only be called once the node's value is fully loaded and
        re-parsing is no longer needed or acceptably thrown away for restoration
        of memory.

        Returns:
            ``self``, to allow chaining.
        """
        # TODO: Archive context here. Archive in parser?
        self._ctx = None
        return self


    def tell(self) -> int:
        """Return the absolute byte offset of the start of this node's data.

        Returns:
            The node's start position within the data source.
        """
        return self._reader.tell()


    def set_length(self, length: int) -> Node:
        """Replace the internal reader with a ``Range`` of ``length`` bytes.

        Args:
            length: Number of bytes in this node's data region.

        Returns:
            ``self``, to allow chaining.
        """
        self._reader = Range(self._reader.dup(), length)
        return self


    def has_length(self) -> bool:
        """Return whether this node's length is known.

        It is known when the node's reader is a ``Range``, unless that range is
        open-ended over data whose length is still pending.
        """
        return isinstance(self._reader, Range) and not self._reader.is_pending()


    def length(self) -> Optional[int]:
        """Return the byte length of this node's data region.

        Returns:
            The number of bytes in the node's ``Range``, or ``None`` when the
            length is not yet known (the node's reader is a plain ``Cursor``, or
            an open-ended ``Range`` whose length is pending).
        """
        if not self.has_length():
            return None
        return self._reader.length()


    def ends_at(self, offset: int) -> bool:
        """Return whether ``offset`` is at or past the end of this node's data.

        A plain ``Cursor`` reader has no end (``False``). An open-ended range
        whose length is pending may decode a little further to tell.

        Raises:
            EndOfDataException: If a pending range cannot tell yet.
        """
        if isinstance(self._reader, Range) and self._reader.is_pending():
            return self._reader.ends_at(offset)
        length = self.length()
        return length is not None and offset >= self.tell() + length


    def load(self, recursion: Optional[RecursionControl] = None) -> Optional[Node]:
        """Parse this node's data region and populate ``_value``.

        Drives the parser state machine until ``EndOfNodeException`` (success),
        ``EndOfDataException`` (propagated), or ``UnsupportedFormatException``
        (propagated) is raised.  Whenever the state machine registers
        descendant nodes they are immediately loaded in depth-first order,
        subject to ``recursion`` constraints.

        ``load()`` manages ``RecursionControl`` lifetime, enabling different
        behaviors per call and managing recursion depth relative to the
        current node.

        CAUTION: Recursion control is a mechanism that allows parsers to delegate recursion
        decisions to the caller or user of the API. It does not enforce or provide
        tight controls over the parts of the Node tree that get processed.

        RULE: load() should handle the recursive behavior, not the parser state.

        RULE: Leaky abstraction when recursion policy stored in Node or NodeContext!

        NOTE: json parsing is weird because you have to recurse every time. Since I
        implemented JSON first, I believe its driving some of the anti-patterns in pparse.
        If we want to save on memory for JSON, we could theoretically parse and allocate
        nodes and as we complete branches of a depth first parse we deallocated.
        I naturally want to do this for recursive=False, but since recursive=False
        is default, it makes it feel like unnecessary thrashing of the CPU.

        Args:
            recursion: An optional ``RecursionControl`` that limits how deeply
                the parse tree is expanded.  When ``None`` all reachable
                descendants are loaded eagerly.

        Returns:
            ``self`` if loading completed, ``None`` if ``recursion`` halted
            loading before any state was run.

        Raises:
            EndOfDataException: If the data source is exhausted unexpectedly.
            UnsupportedFormatException: If the data does not match the expected
                format.
        """

        ctx = self._ctx

        # Rule R2: a node with no context, or whose context has nothing to run and no
        # initial snapshot, is complete when it has a value. Without a value it can only
        # be rebuilt by re-parsing an ancestor.
        if ctx is None or (not ctx._state_stack and ctx._init_snapshot is None):
            if self._value is not UNLOADED_VALUE:
                return self
            return self._replay_from_ancestor()

        # Loaded, with nothing left to run: finished earlier, or imported without a context.
        # (Re-running a finished node's last state is not safe: e.g. a pickle stream's last
        # state reads the next opcode.)
        if self._value is not UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
            return self

        # Increment the depth on entrance to load().
        # NOTE: Checking for recursion here because we don't want to mess with reentrant
        #       states and we don't want to wipe or confuse _descendants todo lists.
        # CAUTION:
        # - states can add multiple branches at once.
        # - states can iterate multiple times in a single "depth level"
        if recursion is not None:
            if recursion.stopped(self):
                return None
            recursion.increase_depth()

        # Unloaded after it finished (unload()) or imported unloaded: start over.
        if self._value is UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
            ctx._restart(self)

        # Remember how this node started so it can be re-parsed later.
        if ctx._init_snapshot is None:
            ctx._capture_init(self)

        # Maybe a naughty pattern, but for now we retry until
        # Retry until state returns UnsupportedFormatException or EndOfNodeException
        try:
            # RULE: AGAIN is a Parser return. Not a Node is complete status!
            res = AGAIN
            while res in (AGAIN, NEXT):
                # Finish descendants queued earlier first. (On a fresh load the queue is
                # empty; on a resumed load it holds the child that was interrupted.)
                self._load_descendants(recursion)

                if res == NEXT and len(ctx._state_stack) > 1:
                    # Throw it away.
                    ctx._pop_state()

                state = ctx.state()
                res = state.parse_data(self)
                if res not in VALID_RESULTS:
                    raise UnsupportedFormatException(
                        f"{type(state).__name__}.parse_data returned {res!r} at offset {ctx.tell()} "
                        "(states must return AGAIN, NEXT or ASCEND, or raise)"
                    )

            self._load_descendants(recursion)
            ctx._done = True

        except EndOfNodeException:
            ctx._done = True
        except EndOfDataException:
            raise
        except UnsupportedFormatException:
            raise

        finally:
            # Decrement the depth on exit from load() (exceptions included).
            if recursion is not None:
                recursion.decrease_depth()

        return self


    def _load_descendants(self, recursion: Optional[RecursionControl]) -> None:
        """Load the descendants the parser queued, in order.

        - The parser is responsible for populating ``_descendants``.
        - A child stays queued until its ``load()`` returns, so a parse interrupted
          by ``EndOfDataException`` can resume with that child.
        """
        descendants = self.ctx()._descendants
        while descendants:
            child = descendants[0]
            # TODO: use try/except to push forward, even on failure.
            child.load(recursion=recursion)
            if descendants and descendants[0] is child:
                descendants.pop(0)


    # ----- R2 replay -----
    def _replay_parent(self) -> Optional[Node]:
        """Return the parent used for replay (context parent, or the parent recorded on import)."""
        if self._ctx is not None and self._ctx._parent is not None:
            return self._ctx._parent
        return getattr(self, "_xml_parent", None)


    def _replay_from_ancestor(self) -> Node:
        """Rebuild this node's value by re-parsing the nearest restartable ancestor.

        A replica of the ancestor is re-parsed from its initial snapshot, and the
        node at the same offset with the same class in the replica's tree supplies
        the value.

        Raises:
            NotImplementedError: If no ancestor can be re-parsed, or the replica
                has no matching node.
        """
        ancestor = self._replay_parent()
        while ancestor is not None and (ancestor._ctx is None or ancestor._ctx._init_snapshot is None):
            ancestor = ancestor._replay_parent()
        if ancestor is None:
            raise NotImplementedError(
                f"Node at offset {self.tell()} has no context and no value, and no ancestor can re-parse it."
            )

        replica = ancestor._replica()
        replica.load()
        match = _find_node(replica._value, self.tell(), type(self))
        if match is None:
            raise NotImplementedError(
                f"Re-parsing the ancestor at offset {ancestor.tell()} did not produce a "
                f"{type(self).__name__} at offset {self.tell()}."
            )
        self._value = match._value
        return self


    def _replica(self) -> Node:
        """Return a fresh, unloaded copy of this node that restarts from its initial snapshot."""
        ctx = self._ctx
        assert ctx is not None and ctx._init_snapshot is not None
        replica = type(self).__new__(type(self))
        Node.__init__(
            replica,
            self._reader,
            ctx.parser(),
            default_value=UNLOADED_VALUE,
            parent=ctx._parent,
            ctx_class=type(ctx),
        )
        replica._ctx._init_snapshot = ctx._init_snapshot
        replica._ctx._restart(replica)
        return replica


    def unload(self) -> None:
        """Reset this node's value to ``UNLOADED_VALUE`` so it can be re-parsed when needed."""
        # TODO: Do we have context?
        self._value = UNLOADED_VALUE


    def dump(self, depth: int = 0, step: int = 2, dumper: Any = None) -> None:
        """Render this node to the given dumper for debugging or serialization.

        Args:
            depth: Current indentation depth passed to the dumper.
            step: Number of spaces per indentation level.
            dumper: A ``Dumper`` instance; ``Dumper.default()`` is used when
                this is ``None``.
        """
        node_attrs = [f'off="{self.tell()}"']

        if not dumper:
            dumper = Dumper.default()
        dumper.dump("Node", self._value, ' '.join(node_attrs), depth=depth, step=step)


def _find_node(value: Any, offset: int, cls: type) -> Optional[Node]:
    """Depth-first search of a value tree for a node of class ``cls`` at ``offset``."""
    stack = [value]
    seen = set()
    while stack:
        v = stack.pop()
        if id(v) in seen:
            continue
        seen.add(id(v))
        if isinstance(v, Node):
            if type(v) is cls and v.tell() == offset:
                return v
            stack.append(v._value)
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple, set, frozenset)):
            stack.extend(v)
    return None
