"""Which parts of a sparse file are stored (TASK-18.12 D10).

A hole reads as zeros, so ``read()`` cannot tell missing data from stored
zeros. ``extent(fd, offset, size)`` asks the filesystem instead. All
OS-specific calls are here; the backend is chosen once by platform:

- POSIX with hole seeking (``os.SEEK_DATA``): ``lseek`` SEEK_DATA/SEEK_HOLE.
- Windows: ``DeviceIoControl(FSCTL_QUERY_ALLOCATED_RANGES)``. **Never run on
  Windows**: only tested against a fake ``DeviceIoControl``. The structure
  layout is from Microsoft's documentation; the control code values are from
  the CTL_CODE arithmetic of winioctl.h as remembered, not checked there.
- Anything else, and any error: the whole file is stored. A failed query must
  never fail a parse.
"""

from __future__ import annotations

import errno
import os
import struct
import sys
from typing import Any, Callable, Optional, Tuple

Extent = Optional[Tuple[int, int]]

FSCTL_QUERY_ALLOCATED_RANGES = 0x000940CF
ERROR_MORE_DATA = 234
# FILE_ALLOCATED_RANGE_BUFFER: LARGE_INTEGER FileOffset, LARGE_INTEGER Length.
RANGE_BUFFER = struct.Struct("<qq")
_QUERY_SPAN = 1 << 40


def _no_holes(fd: int, offset: int, size: int) -> Extent:
    return (0, size)


def posix_extent(fd: int, offset: int, size: int) -> Extent:
    """The stored run holding ``offset`` (``None`` in a hole). Leaves the file position unchanged."""
    if offset >= size:
        return (0, size)
    try:
        position = os.lseek(fd, 0, os.SEEK_CUR)
    except OSError:
        return (0, size)
    try:
        # One query answers for a whole file without holes (the end is a "hole").
        if os.lseek(fd, 0, os.SEEK_HOLE) >= size:
            return (0, size)
        try:
            data = os.lseek(fd, offset, os.SEEK_DATA)
        except OSError as e:
            if e.errno == errno.ENXIO:
                return None  # a hole up to the end of the file
            raise
        if data > offset:
            return None
        return (offset, os.lseek(fd, offset, os.SEEK_HOLE))
    except OSError:
        return (0, size)
    finally:
        os.lseek(fd, position, os.SEEK_SET)


def _device_io_control(fd: int, code: int, request: bytes, room: int) -> Tuple[bool, bytes, int]:
    """``(ok, output, last error)`` of ``DeviceIoControl`` on the handle of ``fd`` (Windows only)."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    call = kernel32.DeviceIoControl
    call.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    call.restype = wintypes.BOOL
    output = ctypes.create_string_buffer(room)
    returned = wintypes.DWORD(0)
    handle = msvcrt.get_osfhandle(fd)  # type: ignore[attr-defined]
    ok = call(handle, code, request, len(request), output, room, ctypes.byref(returned), None)
    return bool(ok), output.raw[: returned.value], 0 if ok else ctypes.get_last_error()  # type: ignore[attr-defined]


def windows_extent(fd: int, offset: int, size: int, ioctl: Callable[..., Any] = _device_io_control) -> Extent:
    """As ``posix_extent``, from the first allocated range at or after ``offset``."""
    if offset >= size:
        return (0, size)
    try:
        request = RANGE_BUFFER.pack(offset, min(size - offset, _QUERY_SPAN))
        ok, output, error = ioctl(fd, FSCTL_QUERY_ALLOCATED_RANGES, request, RANGE_BUFFER.size)
        if not ok and error != ERROR_MORE_DATA:  # more ranges than we asked room for is expected
            return (0, size)
        if len(output) < RANGE_BUFFER.size:
            return None if ok else (0, size)
        start, length = RANGE_BUFFER.unpack_from(output)
    except Exception:
        return (0, size)
    if start > offset or start + length <= offset:
        return None
    return (offset, min(start + length, size))


def _select() -> Callable[[int, int, int], Extent]:
    if sys.platform == "win32":
        return windows_extent
    if hasattr(os, "SEEK_DATA") and hasattr(os, "SEEK_HOLE"):
        return posix_extent
    return _no_holes


extent = _select()
