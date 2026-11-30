"""Audit an extraction tree for state that XML serialization could not capture.

``audit(root_extraction)`` walks everything reachable from a root
``Extraction`` -- child extractions, parsers, result trees, node values,
contexts, parser states -- and reports:

- ``violations``: values breaking rule R1 (not plain values or nodes),
  including schema objects a context cannot name as a ref.
- ``undeclared``: attributes set on a context or parser state that are not
  declared in its ``XML_FIELDS`` (and would silently be dropped).
- ``unlinked``: extractions used by reachable nodes' parsers that are not part
  of the extraction tree (a nested parser that did not link its extraction).
- ``unregistered``: parsers whose package is not in the registry.

Used by tests (and handy in pdb) to keep parsers honest as they evolve.
"""

from __future__ import annotations

from typing import Any, List, Optional, Set, Tuple

from .node import Node
from .node_context import state_undeclared_fields, state_xml_fields
from .plain import iter_violations


class AuditReport:
    """Findings and counts produced by ``audit``."""


    def __init__(self) -> None:
        self.extractions = 0
        self.parsers = 0
        self.nodes = 0
        self.contexts = 0
        self.violations: List[Tuple[str, str]] = []
        self.undeclared: List[Tuple[str, str, List[str]]] = []
        self.unlinked: List[str] = []
        self.unregistered: List[str] = []


    @property
    def ok(self) -> bool:
        """``True`` when there are no findings."""
        return not (self.violations or self.undeclared or self.unlinked or self.unregistered)


    def __str__(self) -> str:
        lines = [
            f"extractions={self.extractions} parsers={self.parsers} nodes={self.nodes} contexts={self.contexts}",
        ]
        for path, what in self.violations[:50]:
            lines.append(f"  R1 violation: {path}: {what}")
        for path, cls, names in self.undeclared[:50]:
            lines.append(f"  undeclared: {path} ({cls}): {', '.join(names)}")
        for name in self.unlinked:
            lines.append(f"  unlinked extraction: {name}")
        for name in self.unregistered:
            lines.append(f"  unregistered parser: {name}")
        extra = len(self.violations) + len(self.undeclared) - 100
        if extra > 0:
            lines.append(f"  ... and {extra} more")
        return "\n".join(lines)


def audit(root: Any, registry: Optional[Any] = None) -> AuditReport:
    """Walk everything reachable from ``root`` and report serialization hazards.

    Args:
        root: The root ``Extraction`` (any extraction works; its ``root()`` is used).
        registry: ``TypeRegistry`` to check parsers against (default registry if ``None``).

    Returns:
        An ``AuditReport``.
    """
    from .registry import default_registry

    if registry is None:
        registry = default_registry()

    report = AuditReport()
    root = root.root()

    # ----- extraction tree -----
    extractions: List[Any] = []
    stack = [root]
    while stack:
        extraction = stack.pop()
        extractions.append(extraction)
        stack.extend(reversed(extraction.children()))
    linked: Set[int] = {id(e) for e in extractions}
    report.extractions = len(extractions)

    node_queue: List[Tuple[Node, str]] = []
    for extraction in extractions:
        ename = extraction.name() or "<unnamed>"
        for pid, parser in extraction.parsers().items():
            report.parsers += 1
            if parser is not None and not registry.has_parser(parser.module()):
                report.unregistered.append(f"{ename}:{pid} ({parser.module()})")
        for key, result in extraction.results().items():
            if result is not None:
                node_queue.append((result, f"{ename}[{key!r}]"))

    # ----- node trees -----
    seen: Set[int] = set()
    unlinked: List[str] = []


    def enqueue(node: Node, path: str) -> None:
        node_queue.append((node, path))

    while node_queue:
        node, path = node_queue.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        report.nodes += 1

        for vpath, value in iter_violations(node._value, f"{path}.value", on_node=enqueue):
            report.violations.append((vpath, type(value).__name__))

        ctx = node._ctx
        if ctx is None:
            continue
        report.contexts += 1

        source = ctx.parser().source() if ctx.parser() is not None else None
        if source is not None and id(source) not in linked:
            name = source.name() or "<unnamed>"
            if name not in unlinked:
                unlinked.append(name)

        undeclared = ctx._xml_undeclared()
        if undeclared:
            report.undeclared.append((f"{path}.ctx", type(ctx).__name__, undeclared))

        try:
            fields = ctx._xml_fields()
        except (TypeError, KeyError) as e:
            report.violations.append((f"{path}.ctx", f"cannot encode field: {e}"))
            fields = {}
        for name, value in fields.items():
            for vpath, bad in iter_violations(value, f"{path}.ctx.{name}", on_node=enqueue):
                report.violations.append((vpath, type(bad).__name__))

        for i, state in enumerate(ctx._state_stack):
            spath = f"{path}.ctx.states[{i}]"
            names = state_undeclared_fields(state)
            if names:
                report.undeclared.append((spath, type(state).__name__, names))
            for name, value in state_xml_fields(state).items():
                for vpath, bad in iter_violations(value, f"{spath}.{name}", on_node=enqueue):
                    report.violations.append((vpath, type(bad).__name__))

        for i, child in enumerate(ctx._descendants):
            enqueue(child, f"{path}.ctx.descendants[{i}]")

    report.unlinked = unlinked
    return report
