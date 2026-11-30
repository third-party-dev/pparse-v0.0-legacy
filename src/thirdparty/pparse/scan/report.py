"""Scan report (PLAN-scanner §8.2).

One JSON object per line: entry records (``"kind"`` = file/dir/group/...)
and events (``"event"`` = evicted/claim-conflict/...). Streamed to a file
when a path is configured, otherwise kept in memory.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import IO, Any, Dict, Iterator, List, Optional

# Entry statuses
UNMATCHED = "unmatched"
MATCHED = "matched"
CLAIMED = "claimed"
GROUP = "group"
DIRECTORY = "directory"
SKIPPED = "skipped"
PARTIAL = "partial"
ERROR = "error"
DEFERRED = "deferred"
LIMITED = "limited"


class Report:
    """Collects (or streams) report records and keeps summary counts.

    Args:
        path: JSONL file to write; ``None`` keeps records in memory.
    """


    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self._fobj: Optional[IO[str]] = open(path, "w", encoding="utf-8") if path else None
        self._records: List[Dict[str, Any]] = []
        self.status_counts: Counter = Counter()
        self.event_counts: Counter = Counter()


    def entry(self, record: Dict[str, Any]) -> None:
        """Write an entry record (must have ``path`` and ``status``)."""
        self.status_counts[record["status"]] += 1
        self._write(record)


    def event(self, name: str, **fields: Any) -> None:
        """Write an event record."""
        self.event_counts[name] += 1
        self._write({"event": name, **fields})


    def _write(self, record: Dict[str, Any]) -> None:
        if self._fobj is not None:
            self._fobj.write(json.dumps(record, default=str, sort_keys=True) + "\n")
        else:
            self._records.append(record)


    def close(self) -> None:
        if self._fobj is not None:
            self._fobj.close()
            self._fobj = None


    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Iterate all records (re-reads the file when streaming)."""
        if self.path:
            if self._fobj is not None:
                self._fobj.flush()
            with open(self.path, "r", encoding="utf-8") as fobj:
                for line in fobj:
                    yield json.loads(line)
        else:
            yield from self._records


    def summary(self) -> Dict[str, Any]:
        return {"statuses": dict(self.status_counts), "events": dict(self.event_counts)}
