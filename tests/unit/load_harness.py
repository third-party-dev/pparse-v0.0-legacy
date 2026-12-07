"""Helpers for comparing ``Node.load`` drivers (TASK-82).

``run_case`` parses one input and returns everything observable about the load, as plain
data: the state steps in order, the outcome, a snapshot of the tree, and what a
``RecursionControl`` saw. ``test_load_order.py`` runs each input through the reference
driver (``reference_load.py``) and the live one and requires the two records to be equal.

Nothing here loads a node as a side effect of looking at it: ``snapshot`` reads
``_value`` directly, never ``.value``.
"""

from __future__ import annotations

import hashlib
import io
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from reference_load import reference_driver

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.constants import AGAIN, ASCEND, NEXT
from thirdparty.pparse.lib.node import UNLOADED_VALUE, Node

RESULT_NAMES = {AGAIN: "AGAIN", NEXT: "NEXT", ASCEND: "ASCEND"}
DRIVERS = ("reference", "current")


# ----- state-step trace -----


class Runaway(Exception):
    """A load took more state steps than the budget allows (it would not terminate)."""


class Trace:
    """Record every state step (``parse_data`` call and its result) made while active.

    Uses ``sys.setprofile``, so it does not depend on how the driver calls the states.
    It also checks, after each step, that every child the node has queued names that
    node as its context parent (the invariant the loop driver relies on to go back up).

    Attributes:
        events: The first ``keep`` events, for readable failure messages.
        count: Number of events seen.
        bad_parents: Queued children whose context parent is not the queuing node.

    Args:
        keep: How many events to keep in ``events``.
        budget: Raise ``Runaway`` inside the state that starts step number ``budget + 1``.
            Some parsers never finish under a depth limit (the pickle parser re-queues a
            stopped child for ever); the budget turns that into an outcome both drivers
            must reach at the same step. ``None``: no limit.
    """

    def __init__(self, keep: int = 20_000, budget: Optional[int] = 10_000) -> None:
        self.events: List[Tuple[Any, ...]] = []
        self.count = 0
        self.bad_parents: List[Tuple[str, int, int]] = []
        self._keep = keep
        self._budget = budget
        self._steps = 0
        self._hash = hashlib.sha1()
        self._prev: Any = None

    def __enter__(self) -> Trace:
        self._prev = sys.getprofile()
        sys.setprofile(self._hook)
        return self

    def __exit__(self, *exc: Any) -> None:
        sys.setprofile(self._prev)

    def _hook(self, frame: Any, event: str, arg: Any) -> None:
        if event not in ("call", "return") or frame.f_code.co_name != "parse_data":
            return
        node = frame.f_locals.get("node")
        if not isinstance(node, Node):
            return
        ctx = node._ctx
        if event == "call":
            state = frame.f_locals.get("self")
            self._steps += 1
            if self._budget is not None and self._steps > self._budget:
                # Raising from a profile hook removes the hook and raises in the profiled code.
                raise Runaway(f"more than {self._budget} state steps")
            rec: Tuple[Any, ...] = ("step", type(state).__name__, node.tell(), None if ctx is None else ctx.tell())
        else:
            # ``arg`` is None when the state raised.
            rec = ("result", RESULT_NAMES.get(arg, repr(arg)), None if ctx is None else len(ctx._descendants))
            if ctx is not None:
                for child in ctx._descendants:
                    if child._ctx is not None and child._ctx._parent is not node:
                        self.bad_parents.append((type(frame.f_locals.get("self")).__name__, node.tell(), child.tell()))
        self.count += 1
        self._hash.update(repr(rec).encode())
        if len(self.events) < self._keep:
            self.events.append(rec)

    def summary(self) -> Dict[str, Any]:
        return {"count": self.count, "digest": self._hash.hexdigest(), "events": self.events}


# ----- tree snapshot -----


class _Key:
    """Marks a dict key in the snapshot work list."""

    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key


def _scalar(value: Any) -> Tuple[str, Any]:
    if isinstance(value, Node):
        # Only reached for a node used as a dict key (a depth limit can leave one there).
        return ("Node", value.tell())
    if isinstance(value, io.BytesIO):
        raw = value.getvalue()
        return ("BytesIO", (len(raw), hashlib.sha1(raw).hexdigest()))
    if isinstance(value, (bytes, bytearray)):
        return (type(value).__name__, (len(value), hashlib.sha1(bytes(value)).hexdigest()))
    text = repr(value)
    if len(text) > 120:
        return (type(value).__name__, (len(text), hashlib.sha1(text.encode()).hexdigest()))
    return (type(value).__name__, text)


def walk(root: Any) -> Iterator[Tuple[int, Any]]:
    """Yield ``(depth, value)`` for everything reachable from ``root``, depth first, without loading."""
    seen = set()
    stack: List[Tuple[int, Any]] = [(0, root)]
    while stack:
        depth, v = stack.pop()
        yield depth, v
        if isinstance(v, _Key):
            continue
        if isinstance(v, Node):
            if id(v) in seen:
                continue
            seen.add(id(v))
            if v._value is not UNLOADED_VALUE:
                stack.append((depth + 1, v._value))
            continue
        if isinstance(v, (dict, list, tuple, set, frozenset)):
            if id(v) in seen:
                continue
            seen.add(id(v))
            if isinstance(v, dict):
                items: List[Any] = []
                for k, item in v.items():
                    items.append(_Key(k))
                    items.append(item)
            elif isinstance(v, (set, frozenset)):
                items = sorted(v, key=repr)
            else:
                items = list(v)
            stack.extend((depth + 1, item) for item in reversed(items))


def _entries(root: Any) -> Iterator[Tuple[Any, ...]]:
    """One plain tuple per value under ``root``: what it is and, for a node, where its parse stands."""
    seen = set()
    for depth, v in walk(root):
        if isinstance(v, _Key):
            yield (depth, "key") + _scalar(v.key)
        elif isinstance(v, Node):
            if id(v) in seen:
                yield (depth, "node-again", v.tell())
                continue
            seen.add(id(v))
            ctx = v._ctx
            position = None
            if ctx is not None:
                position = (
                    ctx._done,
                    tuple(type(s).__name__ for s in ctx._state_stack),
                    ctx.tell(),
                    tuple(c.tell() for c in ctx._descendants),
                    ctx._init_snapshot is not None,
                )
            yield (depth, "node", type(v).__name__, v.tell(), v.length(), v._value is not UNLOADED_VALUE, position)
        elif v is UNLOADED_VALUE:
            yield (depth, "unloaded")
        elif isinstance(v, (dict, list, tuple, set, frozenset)):
            yield (depth, type(v).__name__, len(v))
        else:
            yield (depth,) + _scalar(v)


def snapshot(root: Any) -> List[Tuple[Any, ...]]:
    """A plain, comparable description of the tree under ``root`` and of each node's parse position."""
    return list(_entries(root))


def snapshot_digest(root: Any, keep: int = 2_000) -> Dict[str, Any]:
    """``snapshot`` for trees too large to hold as a list: a count, a digest, and the first ``keep`` entries."""
    digest = hashlib.sha1()
    head: List[Tuple[Any, ...]] = []
    count = 0
    for entry in _entries(root):
        count += 1
        digest.update(repr(entry).encode())
        if len(head) < keep:
            head.append(entry)
    return {"count": count, "digest": digest.hexdigest(), "events": head}


def nodes_of(root: Any) -> List[Node]:
    """Every distinct node under ``root`` (loaded parts only), depth first."""
    out: List[Node] = []
    seen = set()
    for _depth, v in walk(root):
        if isinstance(v, Node) and id(v) not in seen:
            seen.add(id(v))
            out.append(v)
    return out


def load_the_rest(root: Any, rounds: int = 50) -> None:
    """Load every node under ``root`` that is not complete, one at a time, as a caller walking the tree would.

    A node made with a starting value and then skipped has a value but is not complete,
    so this goes by ``is_complete()``.
    """
    before = None
    for _ in range(rounds):
        todo = [node for node in nodes_of(root) if not node.is_complete() or node._value is UNLOADED_VALUE]
        # (Some nodes are never "complete": a parser can fill one in without running states on it.)
        if [id(node) for node in todo] == before:
            return
        before = [id(node) for node in todo]
        for node in todo:
            if not node.is_complete() or node._value is UNLOADED_VALUE:
                node.load()
    raise AssertionError("loading the incomplete nodes keeps producing new ones")


def values(tree: List[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
    """A ``snapshot`` without the parse positions: what the tree holds, not how it was reached."""
    return [entry[:6] if len(entry) > 2 and entry[1] == "node" else entry for entry in tree]


# ----- RecursionControl with a recording callback -----


class Stop(Exception):
    """Raised by a recording callback to abort a load (as the scanner's node limit does)."""


def make_recursion(spec: Optional[Dict[str, Any]]) -> Tuple[Optional[pparse.RecursionControl], List[Tuple[int, int]]]:
    """Build a ``RecursionControl`` from ``spec`` and return it with the list its callback fills.

    Spec keys: ``min_depth``, ``max_depth``, ``stop_every`` (callback stops at every n-th
    node it is asked about), ``raise_after`` (callback raises ``Stop`` after n nodes).
    The list records ``(node offset, current depth)`` for each callback call.
    """
    seen: List[Tuple[int, int]] = []
    if spec is None:
        return None, seen
    stop_every = spec.get("stop_every")
    raise_after = spec.get("raise_after")
    callback: Optional[Callable[[Node], bool]] = None
    if stop_every or raise_after or spec.get("record"):

        def callback(node: Node) -> bool:
            seen.append((node.tell(), control.current_depth()))
            if raise_after and len(seen) > raise_after:
                raise Stop(f"stopped after {raise_after} nodes")
            return bool(stop_every) and len(seen) % stop_every == 0

    control = pparse.RecursionControl(
        min_depth=spec.get("min_depth", 0),
        max_depth=spec.get("max_depth", pparse.RecursionControl.MAX_DEPTH),
        callback=callback,
    )
    return control, seen


# ----- running one case -----


def _outcome(fn: Callable[[], Any]) -> str:
    try:
        fn()
    except Exception as e:  # compared between drivers, so any error is data here
        return f"{type(e).__name__}: {e}"
    return "ok"


def growing_extraction(doc: bytes, cut: int, name: str) -> Tuple[io.BytesIO, Any]:
    """An extraction over a source that holds ``doc[:cut]`` now and can be completed later.

    The source is a stored (uncompressed) derived stream of declared length ``len(doc)``,
    read through an open-ended range, which is how pparse models data that is still
    arriving.
    """
    buf = io.BytesIO(doc[:cut])
    data = pparse.DerivedData(pparse.BytesIoData(buf), "stored", 0, len(doc), None)
    return buf, pparse.BytesExtraction(name=name, reader=pparse.Range.open_ended(data.open()))


def fixed_extraction(doc: bytes, name: str) -> Any:
    source = pparse.BytesIoData(io.BytesIO(doc))
    return pparse.BytesExtraction(name=name, reader=pparse.Range(source.open(), source.length))


def new_root(extraction: Any, module: Any, key: str, options: Dict[str, Any]) -> Node:
    """Create the root node. ``module`` is a registry name or a ``configure_pparser`` function."""
    factory = module if callable(module) else pparse.default_registry().parser(module)
    return factory(**options)(extraction, key).new_result_root()


def touch(root: Node, limit: int = 60) -> List[Tuple[int, str]]:
    """Load unloaded nodes one by one through ``.value``, then unload and reload a few complete ones.

    Returns ``(node offset, outcome)`` for each attempt.
    """
    out: List[Tuple[int, str]] = []
    for node in nodes_of(root):
        if len(out) >= limit:
            break
        if node._value is UNLOADED_VALUE:
            out.append((node.tell(), _outcome(lambda n=node: n.value)))
    reloaded = 0
    for node in nodes_of(root):
        if reloaded >= 8:
            break
        if node is not root and node.can_reparse() and node.is_complete() and node.is_loaded():
            node.unload()
            out.append((node.tell(), "reload " + _outcome(lambda n=node: n.value)))
            reloaded += 1
    return out


def run_case(
    doc: bytes,
    module: Any,
    key: str,
    name: str,
    options: Optional[Dict[str, Any]] = None,
    *,
    driver: str,
    cut: Optional[int] = None,
    grow: bool = False,
    recursion: Optional[Dict[str, Any]] = None,
    touching: bool = False,
) -> Dict[str, Any]:
    """Parse ``doc`` with ``driver`` and return a plain record of everything observable.

    Args:
        doc: The whole input.
        module, key, name, options: Parser registry name, result key, extraction name, parser options.
        driver: ``"reference"`` or ``"current"``.
        cut: Parse only ``doc[:cut]`` (``None``: all of it).
        grow: With ``cut``: use a source that is then completed, and load again (resume).
        recursion: ``make_recursion`` spec for the first load.
        touching: Afterwards load leftover unloaded nodes through ``.value`` (see ``touch``).
    """
    if driver not in DRIVERS:
        raise ValueError(driver)
    options = options or {}
    record: Dict[str, Any] = {}

    def body() -> None:
        buf = None
        if cut is not None and grow:
            buf, extraction = growing_extraction(doc, cut, name)
        else:
            extraction = fixed_extraction(doc if cut is None else doc[:cut], name)
        control, seen = make_recursion(recursion)
        with Trace() as trace:
            root = new_root(extraction, module, key, options)
            record["first"] = _outcome(lambda: root.load(recursion=control))
        record["first_trace"] = trace.summary()
        record["bad_parents"] = list(trace.bad_parents)
        record["first_tree"] = snapshot(root)
        if control is not None:
            record["recursion"] = (control.current_depth(), control.deepest_depth(), seen)
        if buf is not None:
            buf.seek(0, io.SEEK_END)
            buf.write(doc[cut:])
            with Trace() as trace:
                record["resumed"] = _outcome(lambda: root.load())
            record["resumed_trace"] = trace.summary()
            record["bad_parents"] += trace.bad_parents
            record["resumed_tree"] = snapshot(root)
        if touching:
            with Trace() as trace:
                record["touched"] = touch(root)
            record["touched_trace"] = trace.summary()
            record["bad_parents"] += trace.bad_parents
            record["touched_tree"] = snapshot(root)

    if driver == "reference":
        with reference_driver():
            body()
    else:
        body()
    return record


def explain(reference: Dict[str, Any], current: Dict[str, Any]) -> str:
    """Describe the first difference between two ``run_case`` records (empty when equal)."""
    for field in sorted(set(reference) | set(current)):
        a, b = reference.get(field), current.get(field)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict) and "events" in a:
            ea, eb = a["events"], b["events"]
            for i in range(min(len(ea), len(eb))):
                if ea[i] != eb[i]:
                    lo = max(0, i - 3)
                    return (
                        f"{field}: step {i} differs\n  reference: {ea[lo : i + 2]}\n  current:   {eb[lo : i + 2]}"
                        f"\n  (counts {a['count']} vs {b['count']})"
                    )
            return f"{field}: {a['count']} events (reference) vs {b['count']} (current); common prefix equal"
        if isinstance(a, list) and isinstance(b, list):
            for i in range(min(len(a), len(b))):
                if a[i] != b[i]:
                    return f"{field}: entry {i} differs\n  reference: {a[i]!r}\n  current:   {b[i]!r}"
            return f"{field}: {len(a)} entries (reference) vs {len(b)} (current)"
        return f"{field}:\n  reference: {a!r}\n  current:   {b!r}"
    return ""
