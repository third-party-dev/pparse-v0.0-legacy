"""Node — the core data unit of the pparse parse-tree."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Type
from .reader import Reader, Range
from .constants import AGAIN, NEXT
from .exceptions import (
    EndOfNodeException,
    NestedLoadError,
    UnsupportedFormatException,
    strict_loads_enabled,
)
from .node_context import NodeContext
from .state import VALID_RESULTS

# TODO: Dumper should not be using thirdparty.pparse.lib if called here.
from thirdparty.pparse.dump import Dumper
from thirdparty.pparse.dump import _drive as _drive_dump

if TYPE_CHECKING:
    from .parser import Parser


log = logging.getLogger(__name__)


class UnloadedValue:
    """Sentinel object used as the default value of a ``Node`` before it is parsed.

    A single module-level instance ``UNLOADED_VALUE`` is used everywhere.
    """


    def __repr__(self) -> str:
        return "<UNLOADED_VALUE />"


UNLOADED_VALUE = UnloadedValue()

# Answers of Node._begin_load.
_RUN, _SKIP, _STOPPED = 1, 2, 3


class _Stepping(threading.local):
    """Per thread: the node whose state step is running right now (``None`` between steps).

    ``Node.load()`` uses it to notice a load that a state started. (A thread-local
    attribute rather than a ``ContextVar``: it is written twice per state step, and
    setting a ``ContextVar`` costs several times more.)
    """

    node: Optional["Node"] = None


_STEPPING = _Stepping()

# State classes already reported for starting a load (one warning each).
_NESTED_REPORTED: Set[str] = set()


class RecursionControl:
    """Decides how far down the tree ``Node.load`` goes.

    ``RecursionControl`` is passed to ``Node.load`` to give callers
    fine-grained control over which parts of the parse tree are eagerly
    expanded.  Before a node is loaded, ``stopped`` is asked whether to
    skip it.

    The name is historical: ``Node.load`` is a loop and does not recurse. The
    "depth" here is the number of nodes the loop has entered and not finished:
    the node ``load`` was called on is asked about at depth 0, a child it queued
    at depth 1, and so on. The counter is back at its starting value when
    ``load`` returns or raises.

    What can be skipped. A parser marks a queued child as *required* when the node
    that queued it cannot go on correctly until the child is complete: a later
    state reads it, or the parent's next byte is only known once the child has been
    parsed (a JSON array, a tar entry). A required child is always loaded:
    ``max_depth`` is not applied to it and the callback's answer is not used. The
    callback is still called for it, so a node count stays right and a callback
    that raises still ends the load; ``must_load()`` tells the callback that
    "skip" is not available. What a required child queues is decided by its own
    marks. So a limit only skips children the parse can do without; for a
    sequential format (JSON, XML, pickle) that is none, and the whole tree is
    loaded.

    Args:
        min_depth: Nodes at depths below this value are always loaded,
            ignoring ``max_depth`` and the callback.
        max_depth: Nodes at depths above this value are not loaded, unless they
            are required.
        callback: An optional callable that receives a ``Node`` and returns
            ``True`` to skip that node.  Called when
            ``min_depth <= cur_depth <= max_depth``, and for a required node at
            any depth from ``min_depth`` on (its answer is then ignored).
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
        self._must_load = False


    def stopped(self, node: Node) -> bool:
        """Return whether ``node`` should be skipped.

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


    def required(self, node: Node) -> None:
        """Note that ``node`` is being loaded whatever this control would answer.

        ``Node.load`` calls this in place of ``stopped`` for a required node. The
        callback is called (from ``min_depth`` on) so it can count the node or raise;
        what it returns is ignored.

        Args:
            node: The required ``Node`` that is about to be loaded.
        """
        if self.cb is not None and self.cur_depth >= self.min_depth:
            self._must_load = True
            try:
                self.cb(node)
            finally:
                self._must_load = False


    def must_load(self) -> bool:
        """Whether the callback is being called for a node that is loaded whatever it answers.

        Returns:
            ``True`` inside a callback call made for a required node.
        """
        return self._must_load


    def increase_depth(self, amount: int = 1) -> None:
        """Increment the current depth and update the high-water mark.

        Args:
            amount: Number of levels to increase by.
        """
        self.cur_depth += amount
        if self.cur_depth > self.max_seen_depth:
            self.max_seen_depth = self.cur_depth


    def decrease_depth(self, amount: int = 1) -> None:
        """Decrement the current depth.

        Args:
            amount: Number of levels to decrease by.
        """
        self.cur_depth -= amount


    def current_depth(self) -> int:
        """Return the current recursion depth.

        Returns:
            The number of nodes ``Node.load`` has entered and not finished.
        """
        return self.cur_depth


    def deepest_depth(self) -> int:
        """Return the largest depth seen since this instance was created.

        Returns:
            The high-water mark of the depth.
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

        Runs the parser's state machine for this node and for every node the states
        queue below it, in one loop. The loop holds a single pointer to the node it is
        working on and repeats three rules:

        1. If the node has queued children, take the first one. If it has to be
           loaded, it becomes the current node; otherwise it is dropped from the queue.
        2. Else, if the node's last state step returned ``ASCEND``, the node is done:
           go back to its parent (``NodeContext._parent``) and drop it from the
           parent's queue. When that node is ``self``, return.
        3. Else run one state step (``parse_data``) of the node.

        So a state step always runs to its end first (the node's own fields are set
        and its children are queued), then the queued children are loaded in queue
        order, each one together with everything below it, and only then does the
        node's next step run. The order is depth first.

        Nesting in the data costs no Python call depth: the way back up is the parent
        link each context already has, so a document nested 100,000 levels deep loads
        with the default recursion limit.

        A child stays first in its parent's queue until it is done. If the data runs
        out (``EndOfDataException``), calling ``load()`` again walks down the first
        queued children to the node that stopped and continues there. Each node on
        the way keeps what its last step returned (``NodeContext._step_result``), so a
        ``NEXT`` or ``ASCEND`` that was waiting for a child is acted on after the
        child, exactly as if the load had not stopped.

        ``EndOfNodeException`` raised by a state ends that node at once; children it
        still has queued stay queued and unloaded.

        ``recursion`` decides which nodes are loaded; see ``RecursionControl``. It can
        only skip children the parse can do without. A child its parser queued as
        required (``NodeContext.queue(child, required=True)``) is loaded whatever
        ``recursion`` says.

        RULE: states queue children; they never load them. ``load()`` is the only
        place a parse moves from one node to another.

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
        begun = self._begin_load(recursion)
        if begun is not _RUN:
            return self if begun is _SKIP else None

        # Set when a state called this load (it read ``.value`` of an unloaded node, or
        # called ``load()``): the node whose step is running.
        outer = _STEPPING.node
        if outer is not None:
            try:
                self._nested_load(outer)
            except NestedLoadError:
                if recursion is not None:
                    recursion.decrease_depth()
                raise

        node = self
        # Nodes entered and not finished yet (the current node and those above it, up to
        # ``self``). Only a count: it restores ``recursion``'s depth if an error ends the loop.
        open_nodes = 1
        try:
            while True:
                ctx = node._ctx
                try:
                    queue = ctx._descendants
                    if queue:
                        # Rule 1. (On a resumed load the first queued child is the one
                        # that was interrupted.)
                        child = queue[0]
                        if child._begin_load(recursion) is _RUN:
                            parent, node = node, child
                            open_nodes += 1
                            if child._ctx._parent is not parent:
                                raise RuntimeError(
                                    f"node at offset {child.tell()} was queued by the node at offset "
                                    f"{parent.tell()}, which is not its context parent; queue children "
                                    "with Parser.new_node(parent, queue=True)"
                                )
                        elif queue and queue[0] is child:
                            queue.pop(0)
                        continue

                    res = ctx._step_result
                    if res == AGAIN or res == NEXT:
                        # Rule 3. RULE: AGAIN is a state's return value, not a node status.
                        if res == NEXT:
                            if len(ctx._state_stack) > 1:
                                ctx._pop_state()
                            # The NEXT is used up. If the step below stops for more data, the
                            # next load() must not pop again.
                            ctx._step_result = AGAIN
                        state = ctx.state()
                        _STEPPING.node = node
                        res = state.parse_data(node)
                        _STEPPING.node = outer
                        if res not in VALID_RESULTS:
                            raise UnsupportedFormatException(
                                f"{type(state).__name__}.parse_data returned {res!r} at offset {ctx.tell()} "
                                "(states must return AGAIN, NEXT or ASCEND, or raise)"
                            )
                        ctx._step_result = res
                        continue
                except EndOfNodeException:
                    _STEPPING.node = outer

                # Rule 2: the node is done.
                ctx._done = True
                if recursion is not None:
                    recursion.decrease_depth()
                open_nodes -= 1
                if node is self:
                    return self
                child, node = node, ctx._parent
                queue = node._ctx._descendants
                if queue and queue[0] is child:
                    queue.pop(0)
        except BaseException:
            # Put the depth back where this call found it, whatever went wrong.
            _STEPPING.node = outer
            if recursion is not None and open_nodes:
                recursion.decrease_depth(open_nodes)
            raise


    def _nested_load(self, outer: Node) -> None:
        """Report that a state of ``outer`` started loading this node (see ``set_strict_loads``).

        Raises:
            NestedLoadError: In strict mode.
        """
        octx = outer._ctx
        name = type(octx.state()).__name__ if octx is not None and octx._state_stack else "a state"
        message = (
            f"{name} (node at offset {outer.tell()}) loaded the node at offset {self.tell()} from inside "
            "a state step. A state queues the nodes it needs and reads them in a later state; "
            "it never loads them."
        )
        if strict_loads_enabled():
            raise NestedLoadError(message)
        if name not in _NESTED_REPORTED:
            _NESTED_REPORTED.add(name)
            log.warning(message)


    def _begin_load(self, recursion: Optional[RecursionControl]) -> int:
        """Decide whether ``load()`` has to run this node's states, and get it ready if so.

        Returns:
            ``_RUN``: run the states (the context is ready and ``recursion``'s depth
            was increased). ``_SKIP``: nothing to run, the node has its value.
            ``_STOPPED``: ``recursion`` said not to load this node.
        """
        ctx = self._ctx

        # Rule R2: a node with no context, or whose context has nothing to run and no
        # initial snapshot, is complete when it has a value. Without a value it can only
        # be rebuilt by re-parsing an ancestor.
        if ctx is None or (not ctx._state_stack and ctx._init_snapshot is None):
            if self._value is UNLOADED_VALUE:
                self._replay_from_ancestor()
            return _SKIP

        # Loaded, with nothing left to run: finished earlier, or imported without a context.
        # (Re-running a finished node's last state is not safe: e.g. a pickle stream's last
        # state reads the next opcode.)
        if self._value is not UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
            return _SKIP

        # CAUTION:
        # - states can queue several children at once.
        # - a node can run many state steps at one depth level.
        if recursion is not None:
            if ctx._required:
                # The node that queued this one cannot go on without it.
                recursion.required(self)
            elif recursion.stopped(self):
                return _STOPPED

        # Unloaded after it finished (unload()) or imported unloaded: start over.
        if self._value is UNLOADED_VALUE and (ctx._done or not ctx._state_stack):
            ctx._restart(self)

        # Remember how this node started so it can be re-parsed later.
        if ctx._init_snapshot is None:
            ctx._capture_init(self)

        # ctx._step_result is left as it is: a load that stopped while a child was running
        # goes on from what this node's last step returned.

        if recursion is not None:
            recursion.increase_depth()
        return _RUN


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

        Nesting depth adds no Python call depth: the work is the steps returned by
        ``_dump_steps``, run by a loop. A subclass changes what is printed by
        overriding ``_dump_steps``, not this method.

        Args:
            depth: Current indentation depth passed to the dumper.
            step: Number of spaces per indentation level.
            dumper: A ``Dumper`` instance; ``Dumper.default()`` is used when
                this is ``None``.
        """
        steps = self._dump_steps(depth, step, dumper)
        if steps is not None:
            _drive_dump(steps)


    def _dump_steps(self, depth: int = 0, step: int = 2, dumper: Any = None) -> Any:
        """Print this node, or return the steps that do (see ``Dumper._dispatch``)."""
        node_attrs = [f'off="{self.tell()}"']

        if not dumper:
            dumper = Dumper.default()
        return dumper._dispatch("Node", self._value, ' '.join(node_attrs), depth=depth, step=step)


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
