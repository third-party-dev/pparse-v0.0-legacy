"""Read-only OCDBT generations, ordered keys and lazy value ranges."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tensorstore_ocdbt import MODULE, NUMBERED
from thirdparty.pparse.lazy.tensorstore_ocdbt.layout import MAX_KEY
from thirdparty.pparse.lib.container import GroupExtraction, directory_files
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View

MAX_VISITS = 100_000
MAX_ENTRIES = 100_000
READ_ERRORS = (OSError, ValueError, pparse.EndOfDataException, pparse.UnsupportedFormatException)


@dataclass(frozen=True)
class Value:
    key: bytes
    file: bytes
    offset: int
    length: int
    extraction: pparse.Extraction | None
    decoded: str | None = None
    reason: str | None = None

    def open(self) -> pparse.Range:
        if self.extraction is None:
            raise pparse.EndOfDataException(self.reason or "OCDBT value is unavailable")
        data, start, length = source_window(self.extraction)
        if length is not None and self.offset + self.length > length:
            raise pparse.EndOfDataException("OCDBT value exceeds its backing bytes")
        return pparse.Range(data.open(start + self.offset), self.length)

    def region(self) -> dict:
        return dict(
            kind="missing" if self.extraction is None else "opaque",
            name=self.file, offset=self.offset, length=self.length, evidence=self.reason or "OCDBT value",
        )


@dataclass
class Snapshot:
    generation: int
    values: list[Value]
    complete: bool
    diagnostics: list[str]

    def entries(self, start: bytes | None = None, stop: bytes | None = None) -> Iterator[Value]:
        for value in self.values:
            if stop is not None and value.key >= stop:
                break
            if start is None or value.key >= start:
                yield value

    def lookup(self, key: bytes) -> Value | None:
        low, high = 0, len(self.values)
        while low < high:
            middle = (low + high) // 2
            if self.values[middle].key < key:
                low = middle + 1
            else:
                high = middle
        return self.values[low] if low < len(self.values) and self.values[low].key == key else None


def _safe_path(path: bytes) -> bool:
    return not any(part in (b"", b".", b"..") for part in path.split(b"/")) and not any(
        forbidden in path for forbidden in (b"\0", b"\\", b":")
    )



class Ocdbt(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "tensorstore_ocdbt"
    DEFAULT_NAME = "manifest.ocdbt"

    def __init__(
        self, extraction: pparse.BytesExtraction | None = None, tolerant: bool = True,
        files: Mapping[bytes, pparse.Extraction | Callable[[], pparse.Extraction]] | None = None,
    ) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._files = dict(files or {})
        self._paths: dict[bytes, str] = {}
        self._objects: dict[tuple[bytes, int, int, str], tuple[pparse.Extraction, dict]] = {}
        self._verified_spans: dict[bytes, set[tuple[int, int]]] = {}
        self._located_spans: dict[bytes, set[tuple[int, int]]] = {}
        self._decoded: dict[str, dict] = {}
        self._missing: list[dict] = []
        self._snapshots: dict[int, Snapshot] = {}
        self._versions: dict[int, dict] | None = None
        self._selected: int | None = None
        self.diagnostics: list[str] = []
        if extraction is not None:
            self._files.update(
                (os.fsencode(item.name()), item) for item in extraction.children()
                if isinstance(item.provenance(), pparse.File)
            )
        if isinstance(extraction, GroupExtraction):
            self._files.update((os.fsencode(name), item) for name, item in extraction.members().items())

    def open_fpath(self, fpath: str, recursion: pparse.RecursionControl | None = None) -> Ocdbt:
        path = Path(fpath)
        if path.is_dir():
            path /= "manifest.ocdbt"
        try:
            self._paths = {name: value for name, value in directory_files(path.parent.resolve()) if _safe_path(name)}
        except READ_ERRORS as error:
            self.diagnostics.append(str(error))
        return super().open_fpath(str(path), recursion=recursion)

    def _file(self, name: bytes) -> pparse.Extraction | None:
        if not _safe_path(name):
            return None
        source = self._files.get(name)
        if callable(source):
            try:
                source = source()
            except (OSError, ValueError):
                return None
            self._files[name] = source
        if source is not None:
            return source
        path = self._paths.get(name)
        if path is None:
            return None
        try:
            data = pparse.LazyFileData(path)
            source = pparse.BytesExtraction(
                name=os.fsdecode(name), reader=pparse.Range(data.open(), data.length),
                provenance=pparse.File(path, self._extraction),
            )
        except OSError:
            return None
        self._extraction.add_child(source)
        self._files[name] = source
        return source

    @staticmethod
    def _address(ref: dict, base: bytes) -> tuple[bytes, bytes, int, int]:
        inherited = base + ref["base"]
        return inherited + ref["path"], inherited, ref["offset"], ref["length"]

    @staticmethod
    def _layout(obj: dict) -> dict:
        body = obj.get("layout")
        if body is None:
            raise ValueError(obj.get("opaque", {}).get("evidence", "OCDBT layout is unavailable"))
        data = body.value
        if data.get("invalid") or data.get("unsupported"):
            raise ValueError(data.get("invalid") or data["unsupported"])
        return data

    def _record_spans(self, file: bytes, offset: int, obj: dict, layout: dict | None) -> None:
        end = offset + obj["size"]
        self._located_spans.setdefault(file, set()).add((offset, end))
        verified = self._verified_spans.setdefault(file, set())
        body = obj["body"]
        body_start = offset + body["offset"]
        body_end = body_start + body["length"]
        verified.update(((offset, body_start), (body_end, end)))
        if layout is None:
            return
        inline = sorted((entry["inline_offset"], entry["length"]) for entry in layout.get("entries", ())
                        if "inline_offset" in entry)
        if "decoded_name" in body:
            self._decoded[f"{os.fsdecode(file)}@{offset:x}"] = dict(
                size=body["decoded_length"], body=body["decoded_name"], inline=inline,
            )
        else:
            cursor = body_start
            for start, length in inline:
                verified.add((cursor, body_start + start))
                cursor = body_start + start + length
            verified.add((cursor, body_end))

    def _object(self, file: bytes, offset: int, length: int, kind: str) -> tuple[pparse.Extraction, dict]:
        identity = file, offset, length, kind
        if identity in self._objects:
            return self._objects[identity]
        if len(self._objects) >= MAX_VISITS:
            raise ValueError("OCDBT object visit limit exceeded")
        source = self._file(file)
        if source is None:
            reason = "OCDBT companion unavailable" if _safe_path(file) else "invalid OCDBT companion path"
            self._missing.append(dict(kind="missing", name=file, offset=offset, length=length, evidence=reason))
            raise ValueError(f"{reason}: {file!r}")
        data, base, size = source_window(source)
        if size is None or not 0 <= offset <= offset + length <= size:
            raise ValueError(f"OCDBT object range exceeds companion {file!r}")
        name = f"{kind}-{offset:x}-{length:x}"
        child = next((item for item in source.children() if item.name() == name), None)
        if child is None:
            child = pparse.BytesExtraction.child_of(source, name, pparse.Range(data.open(base + offset), length))
        root = child.results().get(self.RESULT_KEY)
        if root is None:
            factory = pparse.default_registry().parser(MODULE)
            root = factory(expected_kind=kind)(child).new_result_root()
        root.load()
        obj = root.value
        if obj["size"] != length:
            raise ValueError("OCDBT stored object length disagrees with its reference")
        try:
            body = self._layout(obj)
        except ValueError:
            self._record_spans(file, offset, obj, None)
            raise
        self._record_spans(file, offset, obj, body)
        self._objects[identity] = child, obj
        return child, obj

    def _manifest(self, file: bytes) -> dict:
        if file == b"manifest.ocdbt":
            node = self.root_node()
            node.load()
            obj = node.value
            try:
                body = self._layout(obj)
            except ValueError:
                self._record_spans(file, 0, obj, None)
                raise
            self._record_spans(file, 0, obj, body)
            return body
        source = self._file(file)
        if source is None:
            raise ValueError(f"numbered manifest {file!r} is unavailable")
        size = source_window(source)[2]
        if size is None:
            raise ValueError("numbered manifest lacks a bounded extent")
        _, obj = self._object(file, 0, size, "manifest")
        return self._layout(obj)

    def versions(self) -> dict[int, dict]:
        if self._versions is not None:
            return self._versions
        versions: dict[int, dict] = {}
        anchor = self._manifest(b"manifest.ocdbt")
        if anchor["config"]["kind"] == 1:
            candidates = sorted(
                (name for name in set(self._files) | self._paths.keys()
                 if NUMBERED.fullmatch(os.fsdecode(name))), reverse=True,
            )
            for file in candidates:
                try:
                    manifest = self._manifest(file)
                    config = dict(manifest["config"], kind=1)
                    records = manifest["versions"]
                    generation = int(file.split(b".")[1], 16)
                    if (manifest["config"]["kind"] != 0 or config != anchor["config"]
                            or not records or records[-1]["generation"] != generation):
                        raise ValueError("numbered manifest generation or settings disagree with the anchor")
                    versions[generation] = records[-1]
                except READ_ERRORS as error:
                    self.diagnostics.append(f"{file!r}: {error}")
        else:
            versions.update((row["generation"], row) for row in anchor["versions"])
            pending = [(row, b"", frozenset()) for row in reversed(anchor["history"])]
            visited = 0
            while pending:
                row, inherited, ancestors = pending.pop()
                visited += 1
                if visited > MAX_VISITS:
                    self.diagnostics.append("version tree visit limit exceeded")
                    break
                file, base, offset, length = self._address(row["reference"], inherited)
                key = file, offset, length
                try:
                    if key in ancestors:
                        raise ValueError("cycle in the OCDBT version tree")
                    _, obj = self._object(file, offset, length, "version")
                    body = self._layout(obj)
                    if body["height"] != row["height"] or body["arity"] != anchor["config"]["version_tree_arity_log2"]:
                        raise ValueError("version-tree height or arity disagrees with its parent")
                    children = body["entries"]
                    if children[-1]["generation"] != row["generation"]:
                        raise ValueError("version-tree maximum generation disagrees with its parent")
                    if row["height"] == 0:
                        if len(children) != row["generation_count"]:
                            raise ValueError("version-tree generation count disagrees with its parent")
                        versions.update((item["generation"], item) for item in children)
                    else:
                        if sum(item["generation_count"] for item in children) != row["generation_count"]:
                            raise ValueError("version-tree generation count disagrees with its parent")
                        pending.extend((item, base, ancestors | {key}) for item in reversed(children))
                except READ_ERRORS as error:
                    self.diagnostics.append(f"{file!r}@{offset}: {error}")
        self._selected = max(versions, default=None)
        self._versions = dict(sorted(versions.items()))
        return self._versions

    def snapshot(self, generation: int | None = None) -> Snapshot:
        versions = self.versions()
        generation = self._selected if generation is None else generation
        if generation not in versions:
            raise LookupError(f"OCDBT generation {generation!r} is unavailable")
        if generation in self._snapshots:
            return self._snapshots[generation]
        root = versions[generation]
        values, diagnostics = self._keys(root)
        snapshot = Snapshot(generation, values, not diagnostics, diagnostics)
        self._snapshots[generation] = snapshot
        return snapshot

    def _keys(self, root: dict) -> tuple[list[Value], list[str]]:
        if root["reference"] is None:
            return [], []
        pending = [(root["reference"], b"", b"", root["height"], frozenset())]
        values: list[Value] = []
        diagnostics = []
        visited = 0
        key_bytes = 0
        while pending:
            ref, inherited, prefix, height, ancestors = pending.pop()
            visited += 1
            if visited > MAX_VISITS:
                diagnostics.append("OCDBT B+tree visit limit exceeded")
                break
            file, base, offset, length = self._address(ref, inherited)
            identity = file, offset, length
            try:
                if identity in ancestors:
                    raise ValueError("cycle in the OCDBT B+tree")
                child, obj = self._object(file, offset, length, "btree")
                body = self._layout(obj)
                if height != body["height"]:
                    raise ValueError("B+tree height disagrees with parent")
                if height:
                    for row in reversed(body["entries"]):
                        common = prefix + row["common"]
                        if len(common) > MAX_KEY:
                            raise ValueError("OCDBT inherited key prefix exceeds limit")
                        pending.append((row["reference"], base, common, height - 1, ancestors | {identity}))
                    continue
                for row in body["entries"]:
                    key = prefix + row["key"]
                    key_bytes += len(key)
                    if len(key) > MAX_KEY or values and key <= values[-1].key:
                        raise ValueError("OCDBT reconstructed keys are out of order or too long")
                    if len(values) == MAX_ENTRIES or key_bytes > 64 << 20:
                        return values, diagnostics + ["OCDBT snapshot entry budget exhausted"]
                    values.append(self._value(key, file, base, offset, row, child, obj))
            except READ_ERRORS as error:
                diagnostics.append(f"{file!r}@{offset}: {error}")
        if len(values) != root["statistics"]["keys"]:
            diagnostics.append("snapshot key count disagrees with manifest statistics")
        return values, diagnostics

    def _value(
        self, key: bytes, file: bytes, base: bytes, offset: int, row: dict, child: pparse.Extraction, obj: dict,
    ) -> Value:
        if "inline_offset" in row:
            span = obj["body"]
            decoded = span.get("decoded_name")
            if decoded is not None:
                source = next(item for item in child.children() if item.name() == decoded)
                return Value(key, file, row["inline_offset"], row["length"], source, decoded)
            return Value(key, file, offset + span["offset"] + row["inline_offset"], row["length"], self._file(file))
        target, _, start, length = self._address(row["reference"], base)
        source = self._file(target)
        size = source_window(source)[2] if source is not None else None
        if size is None or start + length > size:
            value = Value(key, target, start, length, None, reason="invalid or unavailable companion value range")
            self._missing.append(value.region())
            return value
        self._located_spans.setdefault(target, set()).add((start, start + length))
        return Value(key, target, start, length, source)

    def coverage(self) -> dict:
        root = self.root_node()._value
        if "checksum" in root and "size" in root:
            if b"manifest.ocdbt" not in self._located_spans:
                try:
                    parsed = self._layout(root)
                except ValueError:
                    parsed = None
                self._record_spans(b"manifest.ocdbt", 0, root, parsed)
        names = set(self._files) | self._paths.keys() | {b"manifest.ocdbt"}
        physical = {}
        for name in sorted(names):
            ext = self._files.get(name)
            if name == b"manifest.ocdbt":
                ext = self._extraction
            try:
                if callable(ext) or ext is None and name not in self._paths:
                    size = None
                elif ext is not None:
                    size = source_window(ext)[2]
                else:
                    size = os.stat(self._paths[name], follow_symlinks=False).st_size
            except OSError:
                size = None
            located, gaps = self._measure(self._located_spans.get(name, ()), size)
            understood, _ = self._measure(self._verified_spans.get(name, ()), size)
            physical[name] = dict(size=size, located=located, interpreted=understood, gaps=gaps)
        return dict(files=physical, decoded=self._decoded, missing=self._missing)

    @staticmethod
    def _measure(spans, size: int | None) -> tuple[int, list[dict]]:
        cursor = count = 0
        gaps = []
        for start, end in sorted(spans):
            if start > cursor:
                gaps.append(dict(kind="opaque", name="unreferenced bytes", offset=cursor, length=start - cursor,
                                 evidence="no reachable object or indirect value"))
            count += max(0, end - max(start, cursor))
            cursor = max(cursor, end)
        if size is not None and cursor < size:
            gaps.append(dict(kind="opaque", name="unreferenced bytes", offset=cursor, length=size - cursor,
                             evidence="no reachable object or indirect value"))
        return count, gaps
