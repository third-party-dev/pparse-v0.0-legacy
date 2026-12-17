"""Containers: things that hold entries (directories, archives) (PLAN-scanner §5.3).

A ``Container`` lists the entries of an extraction, samples them for probing,
reads small ones whole (for companion claims) and opens entries as child
extractions on demand. Listing must be cheap: a directory uses ``scandir``, a
zip reads its central directory; nothing is decompressed until an entry is
sampled or opened.

``DirectoryExtraction`` and ``GroupExtraction`` are extractions without bytes
of their own: a directory, and a group of companion files whose bytes are its
anchor's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional

from .data import LazyFileData
from .extraction import BytesExtraction, Extraction
from .identify import PROBE_HEAD, PROBE_TAIL, ProbeInput
from .provenance import DirectoryProvenance, Group, Root
from .reader import Range, Reader


@dataclass
class EntryDesc:
    """One entry of a container.

    Attributes:
        name: Basename.
        path: Path within the scan (``"repo/sub/file.bin"``, ``"repo/a.zip/inner/x.onnx"``).
        size: Size in bytes (``None`` if unknown).
        is_dir: Whether the entry is a directory.
        key: Container-private locator (e.g. a file system path, a zip directory record).
    """

    name: str
    path: str
    size: Optional[int]
    is_dir: bool = False
    key: Any = field(default=None, repr=False)


    @property
    def dirname(self) -> str:
        """Path of the directory (or archive directory) holding this entry."""
        return self.path.rsplit("/", 1)[0] if "/" in self.path else ""


class Container:
    """Interface of a container implementation (directory walker, archive parser)."""


    def entries(self, extraction: Extraction) -> Iterator[EntryDesc]:
        """List the entries directly inside ``extraction`` (archives: all members)."""
        raise NotImplementedError


    def companion_entries(self, extraction: Extraction) -> tuple[Iterator[EntryDesc], bool]:
        """Enumerate entries for scoped lookup, including values without format evidence."""
        return self.entries(extraction), True


    def sample(
        self, extraction: Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        """Return a bounded sample of ``entry`` for probing."""
        raise NotImplementedError


    def read(self, extraction: Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        """Return all of ``entry``'s bytes.

        Raises:
            ValueError: If the entry is larger than ``max_bytes``.
        """
        raise NotImplementedError


    def open_entry(self, extraction: Extraction, entry: EntryDesc) -> Extraction:
        """Create ``entry``'s extraction as a child of ``extraction`` (files: bytes are read lazily)."""
        raise NotImplementedError


class ScopedContainer(Container):
    """A container that can use the scanner's filtered companion namespace."""

    def with_scope(self, files: Mapping[str, Callable[[], BytesExtraction]], complete: bool) -> Container:
        """Bind relative entry paths to lazy openers for this scan batch."""
        raise NotImplementedError


def sample_reader(
    name: str, path: str, reader: Reader, size: int, head: int, tail: int, container: Optional[str] = None
) -> ProbeInput:
    """Sample a random-access reader (start of ``reader`` .. ``size`` bytes)."""
    start = reader.tell()
    head_bytes = reader.peek(min(head, size))
    tail_bytes = b""
    if size > len(head_bytes):
        tail_len = min(tail, size - len(head_bytes))
        tail_bytes = reader.data().open(start + size - tail_len).peek(tail_len)
    data = reader.data()


    def read_at(offset: int, length: int) -> bytes:
        if offset < 0 or offset >= size:
            return b""
        return data.open(start + offset).peek(min(length, size - offset))

    return ProbeInput(name, path, size, head_bytes, tail_bytes, container, read_at)


class DirectoryExtraction(Extraction):
    """A directory: an extraction with no bytes whose entries are files and sub-directories.

    Args:
        path: File system path of the directory.
        name: Extraction name (default: ``path``).
    """


    def __init__(self, path: str, name: Optional[str] = None) -> None:
        super().__init__(name or path, None, DirectoryProvenance(path))
        self._path = path


    def path(self) -> str:
        """File system path of the directory."""
        return self._path


    def data(self) -> None:
        return None


    def open(self) -> Reader:
        raise TypeError(f"directory {self._path!r} has no bytes")


class GroupExtraction(BytesExtraction):
    """A group of companion entries parsed as one unit (PLAN-scanner §7).

    Its bytes are the anchor's (the group parser reads the anchor as its own
    data); the other members are reachable by role through ``members()``. The
    anchor and members are marked ``claimed_by`` this group.

    Args:
        name: Extraction name (default: ``"<anchor name>#group"``).
        anchor: The anchor extraction (must have bytes).
        members: ``{role: extraction}`` of the other members (files or groups).
    """


    def __init__(self, anchor: BytesExtraction, members: Mapping[str, Extraction], name: Optional[str] = None) -> None:
        super().__init__(name=name or f"{anchor.name()}#group", reader=anchor.open(), provenance=Group(anchor, members))
        for member in (anchor, *members.values()):
            member.set_claimed_by(self)


    def anchor(self) -> BytesExtraction:
        return self.provenance().anchor  # type: ignore[union-attr]


    def members(self) -> Mapping[str, Extraction]:
        """``{role: extraction}`` of the members other than the anchor."""
        return dict(self.provenance().members)  # type: ignore[union-attr]


class DirectoryContainer(Container):
    """Lists a ``DirectoryExtraction`` with ``os.scandir`` (sorted by name)."""


    def __init__(self, follow_symlinks: bool = False) -> None:
        self.follow_symlinks = follow_symlinks


    def entries(self, extraction: Extraction) -> Iterator[EntryDesc]:
        if not isinstance(extraction, DirectoryExtraction):
            raise TypeError("DirectoryContainer lists DirectoryExtraction only")
        base = extraction.name()
        with os.scandir(extraction.path()) as it:
            items = sorted(it, key=lambda e: e.name)
        for item in items:
            if item.is_symlink() and not self.follow_symlinks:
                yield EntryDesc(item.name, f"{base}/{item.name}", None, False, ("symlink", item.path))
                continue
            try:
                is_dir = item.is_dir(follow_symlinks=self.follow_symlinks)
                size = None if is_dir else item.stat(follow_symlinks=self.follow_symlinks).st_size
            except OSError:
                yield EntryDesc(item.name, f"{base}/{item.name}", None, False, ("unreadable", item.path))
                continue
            kind = "dir" if is_dir else ("file" if item.is_file(follow_symlinks=self.follow_symlinks) else "special")
            yield EntryDesc(item.name, f"{base}/{item.name}", size, is_dir, (kind, item.path))


    def sample(
        self, extraction: Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        path = entry.key[1]
        size = entry.size or 0
        with open(path, "rb") as fobj:
            head_bytes = fobj.read(min(head, size))
            tail_bytes = b""
            if size > len(head_bytes):
                tail_len = min(tail, size - len(head_bytes))
                fobj.seek(size - tail_len)
                tail_bytes = fobj.read(tail_len)


        def read_at(offset: int, length: int) -> bytes:
            if offset < 0 or offset >= size:
                return b""
            with open(path, "rb") as f:
                f.seek(offset)
                return f.read(min(length, size - offset))

        return ProbeInput(entry.name, entry.path, size, head_bytes, tail_bytes, None, read_at)


    def read(self, extraction: Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size is not None and entry.size > max_bytes:
            raise ValueError(f"{entry.path} is {entry.size} bytes (> {max_bytes})")
        from .memory import admit

        admit(entry.size or 0, "read entry")
        with open(entry.key[1], "rb") as fobj:
            return fobj.read(max_bytes + 1)[:max_bytes]


    def open_entry(self, extraction: Extraction, entry: EntryDesc) -> Extraction:
        kind, path = entry.key
        if entry.is_dir:
            child: Extraction = DirectoryExtraction(path, name=entry.path)
        elif kind == "file":
            data = LazyFileData(path)
            child = BytesExtraction(name=entry.path, reader=Range(data.open(), data.length), provenance=Root(data))
        else:
            raise ValueError(f"cannot open {entry.path} ({kind})")
        extraction.add_child(child)
        return child


def directory_files(root: Any, max_entries: int = 100_000, max_depth: int = 64) -> Iterator[tuple[bytes, str]]:
    """Enumerate bounded relative file paths without following directory or file symlinks."""
    pending = [(b"", os.fspath(root), 0)]
    visited = 0
    while pending:
        prefix, path, depth = pending.pop()
        if depth > max_depth:
            raise ValueError("companion directory depth limit exceeded")
        with os.scandir(path) as entries:
            for entry in entries:
                visited += 1
                if visited > max_entries:
                    raise ValueError("companion listing limit exceeded")
                name = prefix + os.fsencode(entry.name)
                if entry.is_dir(follow_symlinks=False):
                    pending.append((name + b"/", entry.path, depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    yield name, entry.path
