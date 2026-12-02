"""7z as a container: entries come from the file list (PLAN-7z §9)."""

from __future__ import annotations

import zlib
from typing import Any, Iterator

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.sevenzip"
RESULT_KEY = "7z"


def sevenzip_root(extraction: pparse.Extraction) -> pparse.Node:
    """The 7z parse of ``extraction`` (an existing result is reused)."""
    root = extraction.results().get(RESULT_KEY)
    if root is None:
        factory = pparse.default_registry().parser(MODULE)
        root = factory()(extraction, RESULT_KEY).new_result_root()
    root.load()
    return root


def file_extraction(extraction: pparse.Extraction, f: dict) -> pparse.Extraction:
    """A file's data: a child of the archive (Copy folders, empty files) or of its folder's output."""
    if f.get("folder_child") is not None:
        return extraction.children()[f["folder_child"]].children()[f["data_child"]]
    return extraction.children()[f["data_child"]]


class SevenZipContainer(Container):
    """Lists readable files (directories, anti-items and files in unsupported folders are skipped).

    Reading a whole file checks its CRC-32 when the archive records one.
    """


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        seen: dict = {}
        for f in sevenzip_root(extraction)._value["files"]:
            if f.get("data_child") is None:
                continue
            path = f"{extraction.name()}/{f['name']}"
            count = seen.get(path, 0)
            seen[path] = count + 1
            if count:
                path = f"{path}#{count}"
            yield EntryDesc(f["name"].rsplit("/", 1)[-1], path, f["size"], False, f)


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        child = file_extraction(extraction, entry.key)
        return sample_reader(entry.name, entry.path, child.open(), entry.size or 0, head, tail, MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size is not None and entry.size > max_bytes:
            raise ValueError(f"{entry.path} is {entry.size} bytes (> {max_bytes})")
        pparse.memory.admit(entry.size or 0, "read entry")
        data = bytes(file_extraction(extraction, entry.key).open().peek(entry.size or 0))
        crc = entry.key.get("crc")
        if crc is not None and len(data) == entry.size and zlib.crc32(data) & 0xFFFFFFFF != crc:
            raise pparse.UnsupportedFormatException(f"7z file {entry.path} fails its CRC-32")
        return data


    def open_entry(self, extraction: pparse.Extraction, entry: Any) -> pparse.Extraction:
        return file_extraction(extraction, entry.key)
