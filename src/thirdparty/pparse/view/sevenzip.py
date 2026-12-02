"""View of 7z archives: files, folders (coders, solid count, support), member readers, status."""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.sevenzip.container import SevenZipContainer  # noqa: F401  (registers the container)
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)


class SevenZip(View):
    """7z archives."""

    PARSER_MODULE = "thirdparty.pparse.lazy.sevenzip"
    RESULT_KEY = "7z"
    DEFAULT_NAME = "unnamed.7z"


    def files(self) -> List[Dict[str, Any]]:
        """Every file entry's value, in archive order."""
        return self.root_node().value["files"]


    def file(self, name: str) -> Dict[str, Any]:
        """The last entry called ``name``."""
        found = [f for f in self.files() if f["name"] == name]
        if not found:
            raise KeyError(name)
        return found[-1]


    def open(self, name: str) -> pparse.Reader:
        """A ``Reader`` over a file's bytes (``ValueError`` if it has none, e.g. its folder is unsupported)."""
        entry = self.file(name)
        if entry["data_child"] is None:
            raise ValueError(f"{name} has no readable data (status {entry['status']})")
        from thirdparty.pparse.lazy.sevenzip.container import file_extraction

        return file_extraction(self._extraction, entry).open()


    def folders(self) -> List[Dict[str, Any]]:
        return self.root_node().value["folders"]


    def recovered(self) -> Any:
        """The headerless-recovery stream of a cut archive (an extraction), or ``None`` (PLAN-7z §8)."""
        found = self.root_node().value.get("recovered")
        return None if found is None else self._extraction.children()[found["child"]]


    def recovered_chunks(self, chunk: int = 1 << 20) -> Iterator[bytes]:
        """The recovered stream's bytes, as far as the cut data decodes (a heuristic: no names, no sizes)."""
        child = self.recovered()
        if child is None:
            return
        data = child.data()
        pos = 0
        while True:
            try:
                got = bytes(data.open(pos).peek(chunk))
            except pparse.EndOfDataException:
                left = data.known_length() - pos  # the cut: what was decoded before it
                if left > 0:
                    yield bytes(data.open(pos).peek(left))
                return
            if not got:
                return
            yield got
            pos += len(got)


    def status(self) -> Dict[str, Any]:
        root = self.root_node().value
        return {
            "truncated": root.get("truncated", False),
            "recovered": (root.get("recovered") or {}).get("method"),
            "expected_size": root["expected_size"],
            "available": self._extraction.data().length,
            "files": len(root["files"]),
            "folders": len(root["folders"]),
            "unsupported": sorted({f["supported"] for f in root["folders"] if f["supported"] is not True}),
            "complete": self.complete,
        }
