"""View of tar archives: entries, member readers, status; ``open_compressed`` for .tar.gz and friends."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar.container import entry_extraction
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)

_COMPRESSION_MAGIC = ((b"\x1f\x8b\x08", "gzip"),)


class Tar(View):
    """tar archives."""

    PARSER_MODULE = "thirdparty.pparse.lazy.tar"
    RESULT_KEY = "tar"
    DEFAULT_NAME = "unnamed.tar"


    def entries(self) -> List[Dict[str, Any]]:
        """Every entry's value (metadata entries included), in archive order."""
        return [n._value for n in self.root_node()._value["entries"] if isinstance(n._value, dict)]


    def entry(self, path: str) -> Dict[str, Any]:
        """The last real entry called ``path`` (later entries win, as when extracting); hard links resolved.

        Raises ``KeyError`` for a missing path or link target and ``ValueError`` for a cycle of hard links.
        """
        last = {e.get("path"): e for e in self.entries() if e.get("type") not in ("pax", "pax-global")}
        if path not in last:
            raise KeyError(path)
        entry, followed, seen = last[path], [path], {path}
        while entry["type"] == "hardlink" and entry.get("linkpath"):
            target = entry["linkpath"]
            if target in seen:
                start = followed.index(target)
                raise ValueError(f"hard link cycle: {' -> '.join(followed[start:] + [target])[:500]}")
            if target not in last:
                raise KeyError(target)
            followed.append(target)
            seen.add(target)
            entry = last[target]
        return entry


    def open(self, path: str) -> pparse.Reader:
        """A ``Reader`` over a member's bytes."""
        child = entry_extraction(self._extraction, self.entry(path))
        if child is None:
            raise ValueError(f"{path} has no data")
        return child.open()


    def status(self) -> Dict[str, Any]:
        root = self.root_node()._value
        return {
            "entries": len(root["entries"]),
            "dialect": root["dialect"],
            "end": root["end"],
            "partial": [e["path"] for e in self.entries() if e.get("status") == "partial"],
            "recovered": root["recovered"],
            "complete": self.complete,
        }


    def open_compressed(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None) -> Tar:
        """Open ``fpath``; a gzip file is read through its payload (for ``.tar.gz`` without the scanner)."""
        head = open(fpath, "rb").read(4)
        for magic, module in _COMPRESSION_MAGIC:
            if head.startswith(magic):
                from thirdparty.pparse.lazy.gzip.container import derive_payload

                data = pparse.FileData(path=fpath)
                outer = pparse.BytesExtraction(name=fpath, reader=pparse.Range(data.open(), data.length))
                inner = derive_payload(outer, "payload.tar")
                self._extraction = inner
                self.errors = []
                factory = pparse.default_registry().parser(self.PARSER_MODULE)
                try:
                    factory()(inner, self.RESULT_KEY).new_result_root().load(recursion=recursion)
                except pparse.EndOfDataException as e:
                    self._record(e)
                except Exception as e:
                    self._record(e)
                    if not self.tolerant:
                        raise
                return self
        return self.open_fpath(fpath, recursion=recursion)
