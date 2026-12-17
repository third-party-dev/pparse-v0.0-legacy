"""Zarr hierarchy and lazy chunks over directory, archive and OCDBT values."""

from __future__ import annotations

from pathlib import Path


import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr import MODULE, metadata
from thirdparty.pparse.lib.container import directory_files
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.tensorstore_ocdbt import Ocdbt, Snapshot
from thirdparty.pparse.view.zarr_array import READ_ERRORS, Stored, ZarrArray

METADATA_BUDGET = 64 << 20


def _valid(key: str) -> bool:
    return "\\" not in key and "\x00" not in key and all(part not in ("", ".", "..") for part in key.split("/"))


def _entry(key: str, extraction: pparse.Extraction) -> Stored:
    data, offset, length = source_window(extraction)

    def open_value() -> pparse.Range:
        if length is None:
            raise pparse.EndOfDataException("Zarr value length is pending")
        return pparse.Range(data.open(offset), length)

    return Stored(key, length, open_value, dict(file=extraction.name(), offset=offset), extraction)


class Zarr(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "zarr"
    DEFAULT_NAME = ".zarray"

    def __init__(self, extraction: pparse.BytesExtraction | None = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self.values: dict[str, Stored] = {}
        self.metadata: dict[str, dict] = {}
        self.nodes: dict[str, dict] = {}
        self.arrays: dict[str, ZarrArray] = {}
        self.unsupported: dict[str, str] = {}
        self.conflicts: list[str] = []
        self.listing_complete = False
        self._snapshot_root: pparse.Node | None = None
        if extraction is not None and "zarr" in extraction.results():
            self._from_extraction(extraction)

    def root_node(self) -> pparse.Node:
        if self._snapshot_root is not None:
            return self._snapshot_root
        return super().root_node()

    def open_fpath(self, fpath: str, recursion: pparse.RecursionControl | None = None) -> Zarr:
        self._snapshot_root = None
        requested = Path(fpath)
        root = requested if requested.is_dir() else requested.parent
        if (requested.is_dir() or requested.name == "manifest.ocdbt") and (root / "manifest.ocdbt").is_file():
            view = Ocdbt(tolerant=self.tolerant).open_fpath(str(root))
            return self.from_snapshot(view.snapshot(), extraction=view._extraction)
        candidates = (root / name for name in metadata.NAMES) if requested.is_dir() else (requested,)
        anchor = next((path for path in candidates if path.is_file() and not path.is_symlink()), None)
        if anchor is None:
            raise pparse.UnsupportedFormatException(f"no Zarr metadata found at {requested}")
        self.values.clear()
        super().open_fpath(str(anchor), recursion=recursion)
        try:
            for raw, fpath in directory_files(root.resolve()):
                key = raw.decode("utf-8", "backslashreplace")
                if key == anchor.name or not _valid(key):
                    continue
                data = pparse.LazyFileData(fpath)
                child = pparse.BytesExtraction(
                    name=key, reader=pparse.Range(data.open(), data.length),
                    provenance=pparse.File(fpath, self._extraction),
                )
                self._extraction.add_child(child)
                self.values[key] = _entry(key, child)
        except READ_ERRORS as error:
            self._record(error)
            self.listing_complete = False
        else:
            self.listing_complete = True
        self.values[anchor.name] = _entry(anchor.name, self._extraction)
        root = self.root_node()
        root._value["inventory"] = {
            key: dict(name=value.source["file"], length=value.size) for key, value in self.values.items()
        }
        root._value["listing_complete"] = self.listing_complete
        self._load_metadata()
        return self

    def from_snapshot(
        self, snapshot: Snapshot, prefix: bytes = b"", extraction: pparse.Extraction | None = None,
    ) -> Zarr:
        self._extraction = extraction
        self._snapshot_root = None
        self.values.clear()
        if prefix:
            prefix = prefix.rstrip(b"/") + b"/"
        self.listing_complete = snapshot.complete
        for value in snapshot.values:
            if not value.key.startswith(prefix):
                continue
            key = value.key[len(prefix):].decode("utf-8", "backslashreplace")
            if _valid(key):
                self.values[key] = Stored(
                    key, value.length, value.open if value.extraction is not None else None,
                    dict(file=value.file, offset=value.offset, decoded=value.decoded, generation=snapshot.generation),
                    value.extraction,
                )
        self._load_metadata()
        return self

    def _after_load(self) -> None:
        self._from_extraction(self._extraction)

    def _from_extraction(self, extraction: pparse.Extraction) -> None:
        root = extraction.results()["zarr"]
        if not root.is_complete():
            root.load()
        inventory = root.value.get("inventory")
        self.listing_complete = root.value.get("listing_complete", False)
        if inventory is None:
            key = metadata.basename(extraction.name())
            self.values = {key: _entry(key, extraction)}
        else:
            work = [extraction.root()]
            available = {}
            while work:
                item = work.pop()
                available[item.name()] = item
                work.extend(item.children())
            for key, record in inventory.items():
                item = available.get(record["name"])
                if item is None:
                    self.values[key] = Stored(key, record["length"], None, dict(file=record["name"], offset=0))
                else:
                    self.values[key] = _entry(key, item)
        self._load_metadata()

    def _load_metadata(self) -> None:
        self.metadata.clear()
        self.nodes.clear()
        self.arrays.clear()
        self.unsupported.clear()
        self.conflicts.clear()
        budget = METADATA_BUDGET
        factory = pparse.default_registry().parser(MODULE)
        attached = self._extraction.children() if self._extraction is not None else []
        existing = {item.name(): item for item in attached if "zarr" in item.results()}
        for key, stored in sorted(self.values.items()):
            name = metadata.basename(key)
            if name not in metadata.NAMES + metadata.AUXILIARY:
                continue
            if stored.open is None or stored.size is None:
                self.unsupported[key] = "Zarr metadata value is unavailable"
                continue
            budget -= stored.size
            if budget < 0:
                self.unsupported[key] = "Zarr metadata aggregate byte limit exceeded"
                break
            try:
                if self._extraction is not None and stored.source.get("file") == self._extraction.name():
                    root = self.root_node()
                elif key in existing:
                    root = existing[key].results()["zarr"]
                elif (stored.extraction is not None and "generation" not in stored.source
                      and "zarr" in stored.extraction.results()):
                    root = stored.extraction.results()["zarr"]
                else:
                    reader = stored.open()
                    if self._extraction is not None and stored.extraction is not None:
                        if stored.extraction.source() is self._extraction and "generation" not in stored.source:
                            child = stored.extraction
                        else:
                            child = pparse.BytesExtraction.child_of(
                                self._extraction, key, reader,
                                provenance=pparse.Slice(stored.extraction, reader.start(), reader.length()),
                            )
                        root = factory(metadata_name=name)(child).new_result_root()
                    else:
                        root = factory(metadata_name=name).from_reader(reader, name=key).new_result_root()
                root.load()
                self.metadata[key] = root.value
                if "generation" in stored.source and name in metadata.NAMES and self._snapshot_root is None:
                    self._snapshot_root = root
            except READ_ERRORS as error:
                self.unsupported[key] = str(error)
                if not self.tolerant and self._extraction is None:
                    raise
        self._hierarchy()

    def _hierarchy(self) -> None:
        for key, item in self.metadata.items():
            path = key.rpartition("/")[0]
            if item["node_type"] == "auxiliary":
                continue
            if path in self.nodes:
                self.conflicts.append(f"multiple metadata documents for {path!r}")
                self.unsupported[path] = "ambiguous Zarr node metadata"
                continue
            document = item["document"]
            attrs_key = f"{path}/.zattrs" if path else ".zattrs"
            attrs = self.metadata.get(attrs_key, {}).get("document", {}) if item["version"] == 2 else document.get("attributes", {})
            self.nodes[path] = dict(kind=item["node_type"], version=item["version"], attributes=attrs, key=key)
            if item.get("required_extensions"):
                self.unsupported[path] = "unknown required Zarr fields: " + ", ".join(item["required_extensions"])
            if item["node_type"] == "array":
                try:
                    self.arrays[path] = ZarrArray(path, document, self.values, self.listing_complete)
                except (ValueError, TypeError) as error:
                    self.unsupported[path] = str(error)
        for path in self.unsupported.keys() & self.arrays.keys():
            self.arrays[path].unsupported = self.unsupported[path]
        self._check_consolidated()

    def _check_consolidated(self) -> None:
        for key, item in self.metadata.items():
            path, _, name = key.rpartition("/")
            if name == ".zmetadata":
                records = item["document"].get("metadata", {})
                suffix = ""
            elif name == "zarr.json":
                consolidation = item["document"].get("consolidated_metadata")
                if not isinstance(consolidation, dict) or consolidation.get("kind") != "inline":
                    continue
                records = consolidation.get("metadata", {})
                suffix = "/zarr.json"
            else:
                continue
            if not isinstance(records, dict):
                self.conflicts.append(f"invalid consolidation in {key!r}")
                continue
            for name, value in records.items():
                relative = name + suffix
                direct_key = f"{path}/{relative}" if path else relative
                direct = self.metadata.get(direct_key)
                try:
                    different = direct is not None and direct["document"] != value
                except RecursionError:
                    different = True
                if different:
                    self.conflicts.append(f"direct metadata overrides stale {direct_key!r} in {key!r}")

    def array(self, path: str = "") -> ZarrArray:
        return self.arrays[path]

    def coverage(self) -> dict:
        result = {}
        for key, value in self.values.items():
            if key in self.metadata:
                kind, evidence = "metadata", "validated Zarr metadata"
            elif value.open is None:
                kind, evidence = "missing", "backing value unavailable"
            else:
                kind, evidence = "opaque", self.unsupported.get(key, "unparsed Zarr value")
            details = dict(kind=kind, name=key, offset=0, length=value.size, evidence=evidence, source=value.source)
            scope = key
            while "/" in scope and scope not in self.arrays:
                scope = scope.rpartition("/")[0]
            array = self.arrays.get(scope) or self.arrays.get("")
            if kind == "opaque" and array is not None and array.stored_coordinate(key) is not None:
                details.update(kind="chunk", evidence="regular grid chunk key")
                if array.sharding:
                    try:
                        index, payloads = array.shard_index(key)
                        details.update(kind="shard", index=index, payloads=payloads,
                                       opaque=self._shard_gaps(value.size, index, payloads))
                    except READ_ERRORS as error:
                        details.update(kind="opaque", evidence=str(error))
            result[key] = details
        return result

    @staticmethod
    def _shard_gaps(size: int, index: tuple[int, int], payloads: list) -> list[dict]:
        cursor = 0
        gaps = []
        spans = sorted([index, *(span for span in payloads if span is not None), (size, 0)])
        for start, length in spans:
            if start > cursor:
                gaps.append(dict(kind="opaque", name="shard gap", offset=cursor, length=start - cursor,
                                 evidence="unreferenced by the current shard index"))
            cursor = max(cursor, start + length)
        return gaps
