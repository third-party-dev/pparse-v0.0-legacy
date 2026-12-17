"""Expose OCDBT values with their own format evidence to the scanner."""

from __future__ import annotations

import os
from typing import Callable, Iterator, Mapping

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import EntryDesc, ScopedContainer, sample_reader
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput, Rank


class OcdbtContainer(ScopedContainer):
    def __init__(self, files: Mapping[str, Callable] | None = None) -> None:
        self.files = files or {}

    def with_scope(self, files: Mapping[str, Callable], complete: bool) -> OcdbtContainer:
        return OcdbtContainer(files)

    def _snapshot(self, extraction: pparse.Extraction):
        from thirdparty.pparse.view.tensorstore_ocdbt import READ_ERRORS, Ocdbt

        view = Ocdbt(extraction, files={os.fsencode(name): open_entry for name, open_entry in self.files.items()})
        try:
            return view.snapshot()
        except (*READ_ERRORS, LookupError):
            return None

    def companion_entries(self, extraction: pparse.Extraction) -> tuple[Iterator[EntryDesc], bool]:
        snapshot = self._snapshot(extraction)
        if snapshot is None:
            return iter(()), False
        return self._descriptors(extraction, snapshot), snapshot.complete

    @staticmethod
    def _descriptors(extraction: pparse.Extraction, snapshot) -> Iterator[EntryDesc]:
        for row in snapshot.values:
            name = row.key.decode("utf8", "backslashreplace").replace("%", "%25")
            if not name or any(part in ("", ".", "..") for part in name.split("/")):
                continue
            key_path = name.replace("\\", "%5C").replace("\x00", "%00")
            name = key_path.rsplit("/", 1)[-1]
            yield EntryDesc(name, f"{extraction.name()}/{key_path}", row.length, key=row)

    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        snapshot = self._snapshot(extraction)
        if snapshot is None:
            return
        registry = pparse.default_registry()
        infos = [registry.info(module) for module in registry.parsers()]
        budget = 16 << 20
        for entry in self._descriptors(extraction, snapshot):
            if entry.key.extraction is None or not entry.size:
                continue
            if budget <= 0:
                break
            reader = entry.key.open()
            head = bytes(reader.peek(min(4096, entry.size)))
            budget -= len(head)
            sample = ProbeInput(entry.name, entry.path, entry.size, head)
            if any((match := info.run_probe(sample)) and match.rank >= Rank.MAGIC for info in infos):
                yield entry

    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL,
    ) -> ProbeInput:
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail)

    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size > max_bytes:
            raise ValueError("OCDBT value exceeds bounded read limit")
        return bytes(entry.key.open().peek(entry.size))

    def open_entry(self, extraction: pparse.Extraction, entry: EntryDesc) -> pparse.BytesExtraction:
        reader = entry.key.open()
        return pparse.BytesExtraction.child_of(
            extraction, entry.path, reader, provenance=pparse.Slice(entry.key.extraction, reader.start(), entry.size),
        )
