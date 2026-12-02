"""Locators: a byte range described through its whole transform chain (PLAN-checkpoints-3-paths §2).

``locate(target)`` follows the ``Data`` chain under a node, extraction or reader:
each ``DerivedData`` is a **transform** (a codec over a window of its source),
each ``SplicedData`` a **splice** (pieces of its source and zero holes), and the
innermost data a **root** (a file or buffer). Slices share their parent's
``Data``, so consecutive locate steps are already collapsed into one range in
the output coordinates of the nearest transform above.

Reading through a locator (``read``) only reads ``Data``: no parser runs. Each
transform resumes from its closest checkpoint (part 2), so with checkpoints
the cost is bounded by their spacing; ``cost()`` says how much each transform
will decode and from where.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .data import DerivedData, SplicedData


@dataclass(frozen=True)
class Step:
    """One step of a path, outermost first.

    Attributes:
        kind: ``"root"``, ``"locate"``, ``"transform"`` or ``"splice"``.
        offset / length: For ``locate``: the range in the data of this level
            (``length`` ``None`` while pending). For ``splice``: the source span used.
        codec: For ``transform``: the canonical codec name.
        name: A name for people: the smallest extraction holding the range, if known.
        data: The ``Data`` of this level.
    """

    kind: str
    offset: int = 0
    length: Optional[int] = None
    codec: str = ""
    name: str = ""
    data: Any = field(default=None, compare=False, repr=False)


def _target(target: Any) -> Tuple[Any, int, Optional[int]]:
    """``(data, offset, length)`` of a node, extraction or reader."""
    from .extraction import Extraction
    from .node import Node
    from .reader import Range

    if isinstance(target, Node):
        reader = target._reader
        return reader.data(), target.tell(), target.length()
    if isinstance(target, Extraction):
        reader = target.open()
    else:
        reader = target
    if isinstance(reader, Range):
        return reader.data(), reader.start(), reader.final_length()
    data = reader.data()
    total = getattr(data, "length", None)
    return data, reader.tell(), None if total is None else total - reader.tell()


def _splice_span(data: SplicedData, offset: int, length: Optional[int]) -> Tuple[int, int]:
    """The span of source bytes that the spliced range ``[offset, offset + length)`` reads."""
    end = data.length if length is None else offset + length
    lo, hi, pos = None, 0, 0
    for kind, src, n in data.pieces:
        if pos < end and pos + n > offset and kind == SplicedData.DATA:
            a = src + max(0, offset - pos)
            b = src + min(n, end - pos)
            lo = a if lo is None else min(lo, a)
            hi = max(hi, b)
        pos += n
    return (0, 0) if lo is None else (lo, hi - lo)


class Locator:
    """A byte range and the chain of steps that produce it (see the module docstring)."""


    def __init__(self, data: Any, offset: int, length: Optional[int], root: Any = None) -> None:
        self.data, self.offset, self.length = data, offset, length
        self._owners = _owners(root) if root is not None else {}
        steps: List[Step] = []
        while True:
            steps.append(Step("locate", offset, length, name=self._name(data, offset, length), data=data))
            if isinstance(data, DerivedData):
                steps.append(Step("transform", codec=data.codec.name, data=data))
                data, offset, length = data.source, data.offset, data.source_size()
            elif isinstance(data, SplicedData) and data.source is not None:
                span = _splice_span(data, offset, length)
                steps.append(Step("splice", span[0], span[1], data=data))
                data, offset, length = data.source, span[0], span[1]
            else:
                steps.append(Step("root", name=self._root_name(data), data=data))
                break
        steps.reverse()
        self.steps = steps


    # ----- description -----
    def _name(self, data: Any, offset: int, length: Optional[int]) -> str:
        best, best_size = "", None
        end = None if length is None else offset + length
        for name, start, size in self._owners.get(id(data), []):
            inside = start <= offset and (size is None or (end is not None and end <= start + size))
            if inside and (best_size is None or (size is not None and size < best_size)):
                best, best_size = name, size
        return best


    def _root_name(self, data: Any) -> str:
        """The extraction that holds the root data from its start (the largest one)."""
        whole = [(size if size is not None else -1, name) for name, start, size in self._owners.get(id(data), []) if start == 0]
        return max(whole)[1] if whole else ""


    def transforms(self) -> List[Tuple[Step, Step]]:
        """``(transform, locate)`` pairs: each transform and the range needed from its output."""
        return [(s, self.steps[i + 1]) for i, s in enumerate(self.steps) if s.kind == "transform"]


    def text(self) -> str:
        """A label for people and logs, e.g. ``outer.zip@0x1E+0x2A00|deflate-raw!b.tar|gzip!b.tar/f@0x400+0x80``."""
        parts: List[str] = []
        for step in self.steps:
            if step.kind == "root":
                parts.append(step.name or type(step.data).__name__)
            elif step.kind == "transform":
                parts.append(f"|{step.codec}")
            elif step.kind == "splice":
                parts.append(f"|splice@0x{step.offset:X}+0x{step.length or 0:X}")
            else:
                if step.name and step.name not in parts[-1:]:
                    parts.append(f"!{step.name}")
                length = "?" if step.length is None else f"0x{step.length:X}"
                parts.append(f"@0x{step.offset:X}+{length}")
        return "".join(parts)


    def cost(self) -> List[Dict[str, Any]]:
        """Per transform, outermost first: where a read restarts and how much it decodes.

        Worked out from the inside: the range needed from the innermost transform's output
        starts at its closest restore point; the input that restore reads (from that
        point's byte to just past the next restore point after the range, or the end of
        the input) is the range needed from the transform above, and so on outward.

        Keys: ``codec``, ``resume_class``, ``from_out`` (restore point), ``need`` (output
        bytes the level above needs), ``decode`` (output bytes decoded: catch-up plus
        ``need``), ``checkpoints`` (restore points known). A ``start``-class codec, or a
        stream without checkpoints, decodes from 0.
        """
        out: List[Dict[str, Any]] = []
        inner = self.steps[-1]
        lo = inner.offset
        hi = lo + (inner.length or 0)
        for transform, _need in reversed(self.transforms()):
            data = transform.data
            index = getattr(data, "index", None)
            points = sorted({(p.out, p.in_bit) for p in index.restore_points()}) if index is not None else []
            start = max([p for p in points if p[0] <= lo], default=(0, 0))
            after = [p for p in points if p[0] >= hi]
            size = data.source_size()
            in_lo = data.offset + start[1] // 8
            in_hi = data.offset + (after[0][1] // 8 + 1 if after else (size if size is not None else start[1] // 8))
            out.append(
                {
                    "codec": transform.codec,
                    "resume_class": data.codec.resume_class,
                    "from_out": start[0],
                    "need": hi - lo,
                    "decode": max(0, hi - start[0]),
                    "checkpoints": len(points),
                }
            )
            lo, hi = in_lo, max(in_lo, in_hi)
        out.reverse()
        return out


    # ----- actions -----
    def pin(self) -> None:
        """Ask every transform for a checkpoint at the start of the range it must produce (part 2 §5)."""
        for transform, need in self.transforms():
            pin = getattr(transform.data, "pin", None)
            if pin is not None:
                pin(need.offset)


    def read(self, offset: int = 0, length: Optional[int] = None) -> bytes:
        """Read ``length`` bytes (default: to the end) at ``offset`` within the range, through the chain."""
        if length is None:
            total = self.length
            if total is None:
                resolve = getattr(self.data, "resolve", None)
                total = (resolve() if resolve is not None else self.data.length) - self.offset
            length = total - offset
        elif self.length is not None:
            length = min(length, self.length - offset)
        if length <= 0:
            return b""
        return bytes(self.data.open(self.offset + offset).peek(length))


    def stats(self) -> List[Dict[str, Any]]:
        """``DerivedData.stats()`` of every transform, outermost first."""
        return [t.data.stats() for t, _ in self.transforms()]


def _owners(root: Any) -> Dict[int, List[Tuple[str, int, Optional[int]]]]:
    """``id(data) -> [(extraction name, start, size), ...]`` for every extraction under ``root``."""
    from .extraction import BytesExtraction
    from .reader import Range

    owners: Dict[int, List[Tuple[str, int, Optional[int]]]] = {}
    stack = [root.root() if hasattr(root, "root") else root]
    while stack:
        ex = stack.pop()
        stack.extend(ex.children())
        if not isinstance(ex, BytesExtraction) or ex.data() is None:
            continue
        data = ex.data()
        reader = ex.open()
        if isinstance(reader, Range):
            start, size = reader.start(), reader.final_length()
        else:
            start, size = 0, getattr(data, "length", None)
        owners.setdefault(id(data), []).append((ex.name(), start, size))
    return owners


def locate(target: Any, root: Any = None) -> Locator:
    """A ``Locator`` for a node, extraction or reader.

    Args:
        target: A ``Node`` (its range), an ``Extraction`` or a ``Reader``.
        root: Any extraction of the tree, used to name the steps (defaults to
            ``target``'s root when it is an extraction).
    """
    from .extraction import Extraction

    if root is None and isinstance(target, Extraction):
        root = target
    data, offset, length = _target(target)
    return Locator(data, offset, length, root)
