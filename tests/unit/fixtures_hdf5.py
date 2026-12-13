"""HDF5 test data: the files of ``tests/data/hdf5`` and a writer for chains of old-style groups.

The files and ``oracle.json`` (what h5py reads from them) are written by
``tests/labs/hdf5/fixtures.py``; nothing here needs h5py.
"""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA = Path(__file__).parent.parent / "data" / "hdf5"
OLD_STYLE = ["compact.h5", "earliest.h5", "earliest-many.h5", "userblock.h5"]
NEW_STYLE = ["new-v18.h5", "new-v110.h5", "new-latest.h5", "times.h5", "paged.h5", "earliest-extlink.h5"]
# Dense link and attribute storage, extensible array and version 2 B-tree chunk indexes (TASK-18.1.3).
DENSE_STYLE = ["dense-v110.h5", "dense-latest.h5", "latest.h5", "v110.h5"]
# Larger samples that are not in git: written by tests/labs/hdf5/gen.py, with their own oracle.json.
LAB = Path(__file__).parent.parent / "labs" / "hdf5" / "samples"
UNDEF = (1 << 64) - 1
SIGNATURE = b"\x89HDF\r\n\x1a\n"

GROUP = 192  # bytes of one group written by ``chain``
FIRST = 144  # address of the first group
HEAP = 96  # address of the local heap all groups share


@lru_cache(maxsize=None)
def sample(name: str) -> bytes:
    return (DATA / name).read_bytes()


@lru_cache(maxsize=None)
def oracle() -> Dict[str, Any]:
    return json.loads((DATA / "oracle.json").read_text())


@lru_cache(maxsize=None)
def lab_oracle() -> Dict[str, Any]:
    """The oracle of the lab samples; empty when they are not there."""
    path = LAB / "oracle.json"
    return json.loads(path.read_text()) if path.exists() else {}


def patch(data: bytes, offset: int, new: bytes) -> bytes:
    assert 0 <= offset and offset + len(new) <= len(data)
    return data[:offset] + new + data[offset + len(new) :]


def u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def chain(depth: int, last: Optional[int] = None, eof: Optional[int] = None) -> bytes:
    """A file of ``depth`` groups, each holding the next one under the name ``a``.

    Superblock 0 with group K values of 1, so a group is small: an object
    header (40 bytes), a B-tree node (64) and a symbol table node (88). The
    last group is empty, or links to the object header at ``last``.
    """
    size = FIRST + depth * GROUP
    parts: List[bytes] = [
        SIGNATURE + bytes(5) + b"\x08\x08\x00" + struct.pack("<HHI", 1, 1, 0),
        u64(0) + u64(UNDEF) + u64(size if eof is None else eof) + u64(UNDEF),
        u64(0) + u64(FIRST) + bytes(24),
        b"HEAP" + bytes(4) + u64(16) + u64(UNDEF) + u64(HEAP + 32) + bytes(8) + b"a" + bytes(7),
    ]
    for index in range(depth):
        base = FIRST + index * GROUP
        target = base + GROUP if index + 1 < depth else last
        used = 0 if target is None else 1
        parts.append(struct.pack("<BBHII4x", 1, 0, 1, 1, 24) + struct.pack("<HHB3x", 0x11, 16, 0) + u64(base + 40) + u64(HEAP))
        parts.append(b"TREE" + struct.pack("<BBH", 0, 0, used) + u64(UNDEF) * 2 + u64(0) + u64(base + 104) + u64(8) + bytes(16))
        parts.append(b"SNOD" + struct.pack("<BBH", 1, 0, used) + u64(8) + u64(target or 0) + bytes(24) + bytes(40))
    data = b"".join(parts)
    assert len(data) == size
    return data
