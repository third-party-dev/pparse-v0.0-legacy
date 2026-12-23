"""Platform sources for the Python host: files read with ``pread`` (the twin of ``pparse-platform``'s
``SourceSet``). A source's end is final unless the file is added as growing (test mode)."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from .driver import Extent, Sources
from .store import Store, final, pending


class _File:
    def __init__(self, fd: int, growing: bool):
        self.fd = fd
        self.growing = growing
        self.sealed = False

    def size(self) -> int:
        return os.fstat(self.fd).st_size

    def end(self) -> tuple:
        n = self.size()
        return pending(n) if self.growing and not self.sealed else final(n)

    def read_at(self, offset: int, length: int) -> bytes:
        out = b""
        while len(out) < length:
            chunk = os.pread(self.fd, length - len(out), offset + len(out))
            if not chunk:
                break
            out += chunk
        return out


class SourceSet(Sources):
    """Source bytes for the driver, keyed by the store's source ids."""

    def __init__(self):
        self._files: Dict[int, _File] = {}

    def add_file(self, store: Store, path: str, growing: bool = False) -> int:
        fd = os.open(path, os.O_RDONLY)
        f = _File(fd, growing)
        sid = store.source_add("file://" + os.path.realpath(path), "file", f.end())
        self._files[sid] = f
        return sid

    def refresh(self, store: Store, sid: int) -> tuple:
        end = self._files[sid].end()
        store.source_set_end(sid, end)
        return end

    def seal(self, store: Store, sid: int) -> tuple:
        self._files[sid].sealed = True
        return self.refresh(store, sid)

    def length(self, sid: int) -> int:
        return self._files[sid].size()

    def read(self, r: Extent) -> Optional[bytes]:
        f = self._files.get(r.source)
        if f is None:
            return None
        data = f.read_at(r.offset, r.length)
        return data if len(data) == r.length else None

    def read_up_to(self, r: Extent) -> bytes:
        f = self._files.get(r.source)
        return b"" if f is None else f.read_at(r.offset, r.length)

    def close(self) -> None:
        for f in self._files.values():
            os.close(f.fd)
        self._files.clear()
