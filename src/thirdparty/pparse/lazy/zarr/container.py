"""Bind a Zarr metadata result to the scanner's directory or archive namespace."""

from __future__ import annotations

from typing import Callable, Iterator, Mapping

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import EntryDesc, ScopedContainer
from thirdparty.pparse.lib.derive import source_window


class ZarrContainer(ScopedContainer):
    def __init__(self, files: Mapping[str, Callable] | None = None, complete: bool = False) -> None:
        self.files = files or {}
        self.complete = complete

    def with_scope(self, files: Mapping[str, Callable], complete: bool) -> ZarrContainer:
        return ZarrContainer(files, complete)

    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        from thirdparty.pparse.lazy.zarr.metadata import basename

        root = extraction.results().get("zarr")
        if root is None or not root.is_complete():
            return iter(())
        inventory = {}
        key = basename(extraction.name())
        inventory[key] = {"name": extraction.name(), "length": root.value["length"]}
        for key, open_entry in sorted(self.files.items()):
            try:
                item = open_entry()
                length = source_window(item)[2]
                inventory[key] = {"name": item.name(), "length": length}
            except (OSError, ValueError, pparse.EndOfDataException):
                inventory[key] = {"name": None, "length": None}
        root._value["inventory"] = inventory
        root._value["listing_complete"] = self.complete
        # Physical entries are visited by the enclosing directory or archive batch.
        return iter(())
