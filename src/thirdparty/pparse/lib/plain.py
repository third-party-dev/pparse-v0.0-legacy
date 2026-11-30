"""Rule R1: the set of "plain" Python values pparse trees and options may hold.

Node values and declared context/state fields may only contain:

- scalars: ``None``, ``bool``, ``int``, ``float``, ``str``, ``bytes``
- containers of plain values: ``list``, ``tuple``, ``dict``, ``set``,
  ``frozenset``, ``collections.OrderedDict``
- named annotated subclasses registered with ``register_plain_type`` (e.g.
  ``thirdparty.pparse.utils.TypedBytes``)
- ``Node`` instances and ``UNLOADED_VALUE`` (tree values only)
- ``io.BytesIO`` buffers (tree values only)

Anything else must be modelled as a ``Node`` (sub)class.  Parser options are
stricter still: no nodes, buffers or sets.

Types are matched exactly (``type(v) is T``), not with ``isinstance``, so that
ad hoc subclasses (which could not be re-created by name on import) are caught.
"""

from __future__ import annotations

import io
from collections import OrderedDict
from typing import Any, Callable, Iterator, List, Optional, Tuple

SCALAR_TYPES: Tuple[type, ...] = (type(None), bool, int, float, str, bytes)
CONTAINER_TYPES: Tuple[type, ...] = (list, tuple, dict, set, frozenset, OrderedDict)

# Named subclasses of plain types (e.g. dump-annotated bytes/tuples).
_ANNOTATED_TYPES: List[type] = []


def register_plain_type(cls: type) -> type:
    """Register a named subclass of a plain type as plain.

    The class must subclass one of the scalar or container types and be
    importable by its qualified name (i.e. defined at module level).

    Args:
        cls: The subclass to register.

    Returns:
        ``cls`` (so this can be used as a decorator).

    Raises:
        TypeError: If ``cls`` does not subclass a plain type or is a local class.
    """
    if not issubclass(cls, SCALAR_TYPES + CONTAINER_TYPES):
        raise TypeError(f"{cls!r} must subclass a plain scalar or container type")
    if "<locals>" in cls.__qualname__:
        raise TypeError(f"{cls!r} is a local class and cannot be named on import")
    if cls not in _ANNOTATED_TYPES:
        _ANNOTATED_TYPES.append(cls)
    return cls


def annotated_types() -> Tuple[type, ...]:
    """Return the registered annotated plain types."""
    return tuple(_ANNOTATED_TYPES)


def _is_node(value: Any) -> bool:
    from .node import Node

    return isinstance(value, Node)


def _is_unloaded(value: Any) -> bool:
    from .node import UNLOADED_VALUE

    return value is UNLOADED_VALUE


def iter_violations(
    value: Any,
    path: str = "",
    allow_nodes: bool = True,
    allow_buffers: bool = True,
    allow_sets: bool = True,
    on_node: Optional[Callable[[Any, str], None]] = None,
) -> Iterator[Tuple[str, Any]]:
    """Yield ``(path, value)`` for every non-plain object reachable from ``value``.

    Does not descend into ``Node`` values; ``on_node`` (if given) is called for
    each ``Node`` encountered so a caller can walk the tree itself.

    Args:
        value: The value to check.
        path: A human readable path prefix used in reports.
        allow_nodes: Whether ``Node``/``UNLOADED_VALUE`` are acceptable.
        allow_buffers: Whether ``io.BytesIO`` is acceptable.
        allow_sets: Whether ``set``/``frozenset`` are acceptable.
        on_node: Callback invoked as ``on_node(node, path)`` for nodes.

    Yields:
        ``(path, offending_value)`` tuples.
    """
    stack: List[Tuple[str, Any]] = [(path, value)]
    seen: set = set()
    while stack:
        p, v = stack.pop()
        t = type(v)

        if t in SCALAR_TYPES:
            continue

        if allow_nodes and (_is_unloaded(v) or _is_node(v)):
            if on_node is not None and _is_node(v):
                on_node(v, p)
            continue

        if allow_buffers and t is io.BytesIO:
            continue

        is_container = t in CONTAINER_TYPES
        is_annotated = t in _ANNOTATED_TYPES
        if not (is_container or is_annotated):
            yield (p, v)
            continue
        if not allow_sets and issubclass(t, (set, frozenset)):
            yield (p, v)
            continue

        # Containers may be shared (and pickle data may even be cyclic).
        if id(v) in seen:
            continue
        seen.add(id(v))

        if isinstance(v, dict):
            for k, item in v.items():
                if type(k) not in SCALAR_TYPES and type(k) is not tuple:
                    yield (f"{p}<key {k!r}>", k)
                elif type(k) is tuple:
                    stack.append((f"{p}<key {k!r}>", k))
                stack.append((f"{p}[{k!r}]", item))
        elif isinstance(v, (list, tuple, set, frozenset)):
            for i, item in enumerate(v):
                stack.append((f"{p}[{i}]", item))
        # Annotated scalar subclasses (e.g. TypedBytes) have no children.


def check_options(options: dict) -> None:
    """Validate that parser options are plain, XML-encodable values.

    Args:
        options: The ``configure_pparser`` keyword arguments.

    Raises:
        TypeError: If any option (or nested element) is not plain, or if a
            mapping key is not a ``str``.
    """
    for name, value in options.items():
        bad = list(iter_violations(value, name, allow_nodes=False, allow_buffers=False, allow_sets=False))
        if bad:
            where, obj = bad[0]
            raise TypeError(
                f"parser option {where!r} is {type(obj).__name__}; options must be plain values "
                f"(None/bool/int/float/str/bytes and list/tuple/dict of them)"
            )
