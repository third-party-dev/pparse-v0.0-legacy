"""Memory governor (PLAN-scanner §9.2-9.3).

Keeps the process under ``limit`` bytes:

- **Measurement**: resident memory (``/proc/self/statm`` on Linux, ``psutil``
  when installed); without either, the bytes admitted for live results.
- **Admission** (``admit``, installed as the pparse memory hook): every large
  in-memory read asks first. If it would cross the limit the governor evicts
  other results; if that is not enough it raises ``MemoryBudgetExceeded`` and
  the scan records the entry as ``deferred(memory)``.
- **Pressure**: above ``soft`` the scanner stops deepening partial-capable
  parses and relieves memory between entries.
- **Eviction**: least recently used, lowest priority first. A result is evicted
  by unloading its re-parseable nodes (they load again on access) and dropping
  computed derived buffers, in the unit's extraction and the extractions its
  parser created.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, List, Optional

import thirdparty.pparse.lib as pparse

log = logging.getLogger(__name__)

Measure = Callable[[], Optional[int]]


def rss_bytes() -> Optional[int]:
    """Resident set size of this process, or ``None`` if it can't be measured."""
    try:
        with open("/proc/self/statm", "rb") as fobj:
            pages = int(fobj.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        import psutil  # type: ignore[import]

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


@dataclass(eq=False)
class Unit:
    """One evictable result: a parser's root node on an extraction."""

    key: str
    extraction: Any
    root: Any
    priority: int = 0
    max_bytes: Optional[int] = None
    admitted: int = 0
    evicted: int = 0
    stops: List[str] = field(default_factory=list)


class Governor(pparse.MemoryHook):
    """See module docstring.

    Args:
        limit: Hard limit in bytes (``None``: admit everything, never evict).
        soft_ratio: Pressure threshold as a fraction of ``limit``.
        measure: Memory measurement (default ``rss_bytes``; tests inject their own).
        on_evict: Called with each evicted ``Unit`` (the scanner reports it).
    """

    PRESSURE_CACHE = 0.05  # seconds between measurements for pressure checks


    def __init__(
        self,
        limit: Optional[int],
        soft_ratio: float = 0.8,
        measure: Optional[Measure] = None,
        on_evict: Optional[Callable[[Unit], None]] = None,
    ) -> None:
        self.limit = limit
        self.soft = int(limit * soft_ratio) if limit is not None else None
        self._measure = measure or rss_bytes
        self.on_evict = on_evict
        self.units: "OrderedDict[int, Unit]" = OrderedDict()
        self.current: Optional[Unit] = None
        self.peak = 0
        self.evictions = 0
        self.refusals = 0
        self._last = (0.0, 0)
        self._scan_extractions: set = set()


    # ----- measurement -----
    def usage(self) -> int:
        """Current memory use in bytes (measured, or admitted bytes of live units)."""
        measured = self._measure()
        if measured is None:
            measured = sum(u.admitted for u in self.units.values())
        self.peak = max(self.peak, measured)
        self._last = (time.monotonic(), measured)
        return measured


    def pressure(self) -> bool:
        """Whether use is above the soft threshold (cached briefly)."""
        if self.soft is None:
            return False
        stamp, value = self._last
        if time.monotonic() - stamp > self.PRESSURE_CACHE:
            value = self.usage()
        return value > self.soft


    # ----- units -----
    def register(self, unit: Unit) -> Unit:
        self.units[id(unit)] = unit
        self._scan_extractions.add(id(unit.extraction))
        return unit


    def note_scan_extraction(self, extraction: Any) -> None:
        """Extractions created by the scanner itself (eviction stops at them)."""
        self._scan_extractions.add(id(extraction))


    def touch(self, unit: Unit) -> None:
        if id(unit) in self.units:
            self.units.move_to_end(id(unit))


    # ----- admission (pparse memory hook) -----
    def admit(self, nbytes: int, what: str = "") -> None:
        unit = self.current
        if unit is not None and unit.max_bytes is not None and unit.admitted + nbytes > unit.max_bytes:
            self.refusals += 1
            raise pparse.MemoryBudgetExceeded(
                f"{what or 'read'} of {nbytes} bytes exceeds max_bytes {unit.max_bytes} for {unit.key}", nbytes, what
            )
        if self.limit is None:
            if unit is not None:
                unit.admitted += nbytes
            return
        if self.usage() + nbytes > self.limit:
            self.relieve(self.limit - nbytes)
            if self.usage() + nbytes > self.limit:
                self.refusals += 1
                raise pparse.MemoryBudgetExceeded(
                    f"{what or 'read'} of {nbytes} bytes would exceed the memory limit "
                    f"({self.usage()} in use of {self.limit})",
                    nbytes,
                    what,
                )
        if unit is not None:
            unit.admitted += nbytes


    # ----- eviction -----
    def victims(self) -> Iterator[Unit]:
        """Evictable units: lowest priority first, then least recently used."""
        order = list(self.units.values())
        ranked = sorted(enumerate(order), key=lambda iu: (iu[1].priority, iu[0]))
        for _index, unit in ranked:
            if unit is not self.current:
                yield unit


    def relieve(self, target: Optional[int] = None) -> int:
        """Evict until use is at most ``target`` (default: the soft threshold). Returns units evicted."""
        if self.limit is None:
            return 0
        target = self.soft if target is None else target
        count = 0
        for unit in list(self.victims()):
            if self.usage() <= target:
                break
            if self.evict(unit):
                count += 1
                gc.collect()
        return count


    def evict(self, unit: Unit) -> bool:
        """Unload ``unit``'s result (and its parser's nested results). Returns whether anything was freed."""
        freed = False
        stack = [unit.extraction]
        seen = set()
        while stack:
            extraction = stack.pop()
            if id(extraction) in seen:
                continue
            seen.add(id(extraction))
            for root in extraction.results().values():
                freed |= _unload_tree(root)
            data = extraction.data() if hasattr(extraction, "data") else None
            if isinstance(data, pparse.DerivedData) and (data.is_materialized() or data.windowed):
                data.release()
                freed = True
            for child in extraction.children():
                if id(child) not in self._scan_extractions or child is unit.extraction:
                    stack.append(child)
        if freed:
            unit.evicted += 1
            unit.admitted = 0
            self.evictions += 1
            self.units.pop(id(unit), None)
            if self.on_evict is not None:
                self.on_evict(unit)
        return freed


def _unload_tree(root: Any) -> bool:
    """Unload ``root`` if it can be re-parsed, else its re-parseable descendants."""
    if root is None:
        return False
    freed = False
    pending = [root]  # a work list: the depth of the tree is chosen by the data
    while pending:
        node = pending.pop()
        if node.can_reparse():
            if node.is_loaded():
                node.unload()
                freed = True
            continue
        pending.extend(reversed(list(node.child_nodes())))
    return freed
