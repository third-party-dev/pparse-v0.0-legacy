"""tar as a container: entries come from the parser's headers (PLAN-tar §8)."""

from __future__ import annotations

from typing import Any, Iterator, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.tar"
RESULT_KEY = "tar"


def tar_root(extraction: pparse.Extraction, load: bool = True) -> pparse.Node:
    """The tar parse of ``extraction`` (an existing result is reused); loads it, keeping what a cut leaves."""
    root = extraction.results().get(RESULT_KEY)
    if root is None:
        factory = pparse.default_registry().parser(MODULE)
        root = factory()(extraction, RESULT_KEY).new_result_root()
    if load:
        try:
            root.load()
        except pparse.EndOfDataException:
            pass  # a truncated archive: every complete header before the cut is listed
    return root


def entry_extraction(extraction: pparse.Extraction, value: dict) -> Optional[pparse.Extraction]:
    """The data child of an entry value, or ``None`` for entries without data."""
    index = value.get("data_child")
    return None if index is None else extraction.children()[index]


class TarContainer(Container):
    """Lists file entries (links, directories and metadata entries are skipped)."""


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        root = tar_root(extraction)
        seen: dict = {}
        for node in root._value["entries"]:
            v = node._value
            if not isinstance(v, dict) or v.get("data_child") is None:
                continue
            real = v["sparse"]["real_size"] if v.get("sparse") else v["size"]
            path = f"{extraction.name()}/{v['path']}"
            count = seen.get(path, 0)
            seen[path] = count + 1
            if count:
                path = f"{path}#{count}"
            yield EntryDesc(v["path"].rsplit("/", 1)[-1], path, real, False, v)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        child = entry_extraction(extraction, entry.key)
        size = child.open().length() if entry.size is None else entry.size
        return sample_reader(entry.name, entry.path, child.open(), size, head, tail, MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size is not None and entry.size > max_bytes:
            raise ValueError(f"{entry.path} is {entry.size} bytes (> {max_bytes})")
        pparse.memory.admit(entry.size or 0, "read entry")
        return entry_extraction(extraction, entry.key).open().peek(entry.size)


    def open_entry(self, extraction: pparse.Extraction, entry: Any) -> pparse.Extraction:
        return entry_extraction(extraction, entry.key)
