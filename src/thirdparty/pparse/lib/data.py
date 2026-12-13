"""Data source implementations that back ``Cursor`` and ``Range`` objects."""

from __future__ import annotations

import io
import os
import sys
from collections import OrderedDict
import stat
from typing import Any, Optional

from . import sparse
from .exceptions import EndOfDataException, UnsupportedFormatException
from .reader import (
    Cursor,
)

# Data Considerations:
# - DiskData exists in its entirety on disk (even if truncated).
# - TapeData is constantly incoming and recorded (yes to Random Access).
#   - Need to re-mmap when data is appended.
# - StreamData is constantly incoming and only seen once (no to Random Access).

# StreamData may require entire stream to exist in memory, depending on parser
# references. A StreamData buffer can only deallocate data when all parsers
# have indicated they have no more need for the data range.


# Data interface.
class Data:
    """Abstract data backend that provides I/O operations to ``Cursor`` objects.

    ``Data`` subclasses own the access to persistent storage (file, HTTP URL, mmap,
    in-memory ``BytesIO``).  ``Data`` implements ``peek`` for non-advancing reads;
    seek and read are provided with default implementations built on top of
    ``peek``.

    The design keeps offset tracking out of ``Data``: a ``Cursor`` manages
    the current position and passes itself to ``Data`` methods as a handle. A
    ``Cursor`` is not unlike a user-space defined file descriptor.
    """


    def open(self, offset: int = 0) -> Cursor:
        """Return a new ``Cursor`` into this data source at ``offset``.

        Args:
            offset: Initial byte offset for the cursor.

        Returns:
            A ``Cursor`` positioned at ``offset``.
        """
        return Cursor(self, offset)

    DIGEST_ALGOS = ("sha256-sampled", "sha256")


    def data_extent(self, offset: int) -> Optional[tuple]:
        """The run ``(start, end)`` of stored data holding ``offset``, or ``None`` in a hole.

        Only file-backed data knows about holes (sparse files); everything else
        answers that all of it is stored.
        """
        length = getattr(self, "length", None)
        return (0, sys.maxsize if length is None else length)


    def _file_extent(self, fd: int, offset: int) -> Optional[tuple]:
        """``data_extent`` for an open file, remembering the last stored run until the file grows."""
        try:
            size = os.fstat(fd).st_size
        except OSError:
            return Data.data_extent(self, offset)
        cached = self.__dict__.get("_extent_cache")
        if cached is not None and cached[0] == size and cached[1] <= offset < cached[2]:
            return (cached[1], cached[2])
        found = sparse.extent(fd, offset, size)
        if found is not None:
            self._extent_cache = (size, found[0], found[1])
        return found


    @staticmethod
    def sample_offsets(length: int, chunk: int = 1 << 20, samples: int = 16) -> list:
        """Return the deterministic ``(offset, size)`` windows a sampled digest reads.

        The windows are the first chunk, the last chunk and ``samples`` evenly
        spaced chunks in between. They depend only on ``length``, ``chunk`` and
        ``samples``, so an importer can reproduce them. When the windows would
        cover (nearly) everything, a single window over the whole range is used.

        Args:
            length: Number of bytes covered by the digest.
            chunk: Window size in bytes.
            samples: Number of interior windows.

        Returns:
            A sorted list of ``(offset, size)`` tuples.
        """
        if length <= chunk * (samples + 2):
            return [(0, length)]
        span = length - chunk
        offsets = {0, span}
        for i in range(samples):
            offsets.add(span * (i + 1) // (samples + 1))
        return [(off, chunk) for off in sorted(offsets)]


    def digest(
        self, algo: str = "sha256-sampled", chunk: int = 1 << 20, samples: int = 16, length: Optional[int] = None
    ) -> str:
        """Return a hex digest binding an export to this data's bytes.

        - ``"sha256-sampled"``: sha256 over the length plus the windows from
          ``sample_offsets`` (about ``(samples + 2) * chunk`` bytes read
          regardless of total size).
        - ``"sha256"``: sha256 over every byte.

        Reads go through ``peek`` so every backend (file, mmap, HTTP, buffer) works.
        Results are cached on the instance per parameter set.

        Args:
            algo: One of ``DIGEST_ALGOS``.
            chunk: Window/read size in bytes.
            samples: Number of interior windows (sampled only).
            length: Hash only the first ``length`` bytes (defaults to all data).
                Used to verify a prefix of data that has grown since export.

        Returns:
            The digest as a lowercase hex string.

        Raises:
            ValueError: If ``algo`` is unknown, or the length is unknown or too large.
        """
        import hashlib

        if algo not in self.DIGEST_ALGOS:
            raise ValueError(f"unknown digest algo {algo!r}; expected one of {self.DIGEST_ALGOS}")
        total = getattr(self, "length", None)
        if length is None:
            length = total
        if length is None:
            raise ValueError("cannot digest data of unknown length")
        if total is not None and length > total:
            raise ValueError(f"digest length {length} exceeds data length {total}")

        cache = self.__dict__.setdefault("_digest_cache", {})
        key = (algo, chunk, samples if algo == "sha256-sampled" else None, length)
        if key in cache:
            return cache[key]

        h = hashlib.sha256()
        if algo == "sha256-sampled":
            h.update(f"pparse-sampled-v1:{length}:{chunk}:{samples}".encode("ascii"))
            windows = self.sample_offsets(length, chunk, samples)
        else:
            windows = [(off, min(chunk, length - off)) for off in range(0, length, chunk)]

        for offset, size in windows:
            pos = offset
            end = offset + size
            while pos < end:
                data = self.open(pos).peek(min(chunk, end - pos))
                if not data:
                    raise ValueError(f"data ended at {pos} while digesting {length} bytes")
                h.update(data)
                pos += len(data)

        cache[key] = h.hexdigest()
        return cache[key]


    def peek(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes at the cursor's position without advancing offset.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError()


    def seek(self, cursor: Cursor) -> int:
        """Update the underlying file descriptor or upstream libraries internal offset.

        The base implementation is a no-op that returns the cursor's current
        position.  Subclasses that maintain their own file pointer should
        override ``seek``.

        Args:
            cursor: The ``Cursor`` whose offset should be applied.

        Returns:
            The cursor's current byte offset.
        """
        return cursor.tell()


    def read(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes.

        The base implementation uses ``peek``.  Subclasses that can perform a more
        efficient read-and-seek in a single syscall should override ``read``.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Max number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        # Dumb implementation.
        data = self.peek(cursor, length)
        self.seek(cursor)
        return data


'''
  HttpRangedData is very dumb and slow. If we add caching, we can potentially bump the performance
  by more than double. The below metrics are misleading when comparing against each other. You need
  to understand the relationship between Range supported/not-supported, between deque based cache and
  linked list based cache, and the relationship between the application and the target kernels' page
  cache, and finally the fact that I tested all of these on the same system across the local network.

  Takeaways:
    - None of these tests include normal network latency.
    - All of the data from these tests lived in kernels page cache.
    - There were no other users on the system this was tested on.
    - FileData is a bit slower because it keeps file on disk, where HttpCacheData pulls
      most of the relevant data into memory. We could probably cache FileData in a similar
      way for a bit of speedup, especially in non-Linux environments (e.g. Windows).
    - The only meaningful numbers to compare are the Range supported cases where the
      whole file could not fit into memory at once. This shows that we've halved HttpRangedData
      behavior when using a cache.
    - Different formats jump around more so they'll produce different results. To mitigate this,
      there is a deliberate grab of chunks around the request for efficiency. This is similar to
      a CPU "read ahead" behavior (except with include "read behind" too.)

  Test results against `yolov5su_float32.tflite` (36832425 bytes / ~36MB)

    --- Control ---

    FileData with local file IO:
      real    0m0.714s
      user    0m1.006s
      sys     0m2.591s

    --- Naive Implementation ---

    HttpRangedData with Range header (i.e. test-server.py):
      real    0m15.338s
      user    0m9.357s
      sys     0m3.129s

    HttpRangedData without Range header (i.e. python -m http.server):
      * Not tested. (VERY LONG)

   --- Cached _without_ Range ---

    HttpCachedData with chunk_size 4096*1024, chunks 256, without Range header (i.e. python -m http.server):
      Note: 1,073,741,824B / 1GB cache using deque
      Note: Test case only valid when entire target fits in memory.

      real  0m0.573s
      user  0m0.951s
      sys   0m2.645s


    HttpCachedData with chunk_size 4096*256, chunks 1024, without Range header (i.e. python -m http.server):
      Note: 1,073,741,824B / 1GB cache using linked list
      Note: Test case only valid when entire target fits in memory.

      real  0m0.574s
      user  0m0.953s
      sys   0m2.421s


    HttpCachedData with chunk_size 4096, chunks 1024*256, without Range header (i.e. python -m http.server):
      Note: 1,073,741,824B / 1GB cache using linked list
      Note: Test case only valid when entire target fits in memory.
      Note: Bumped chunk count to see if there was a noticeable difference.

      real  0m0.616s
      user  0m1.003s
      sys   0m2.651s

    --- Cached _with_ Range ---

    HttpCachedData with chunk_size 4096, chunks 256, supported Range header (i.e. test-server.py):
      Note: 1,048,576B / 1MB cache using deque

      real  0m8.478s
      user  0m5.617s
      sys   0m2.892s


    HttpCachedData with chunk_size 256, chunks 4096, supported Range header (i.e. test-server.py):
      Note: 1,048,576B / 1MB cache using linked list

      real  0m8.478s
      user  0m5.617s
      sys   0m2.892s


    HttpCachedData with chunk_size 4096*1024, chunks 256, supported Range header (i.e. test-server.py):
      Note: 1,073,741,824B / 1GB cache using deque

      real  0m0.759s
      user  0m1.124s
      sys   0m2.502s


    HttpCachedData with chunk_size 4096*256, chunks 1024, supported Range header (i.e. test-server.py):
      Note: 1,073,741,824B / 1GB cache using linked list

      real  0m0.825s
      user  0m1.200s
      sys   0m2.620s

  Note: AWS has a minimal billable request size of 4K (i.e. 1 byte request is worth 4K in cash.)
'''

from thirdparty.pparse._httpdata import _HttpCachedData


class HttpCachedData(Data):
    """``Data`` backend that fetches remote content via HTTP with a local chunk cache.

    Downloads the target resource in fixed-size chunks and keeps a bounded
    LRU-style cache in memory.  Supports servers that advertise
    ``Accept-Ranges: bytes``; falls back to a "download from beginning" when Range
    requests are not available.

    Args:
        url: The full HTTP/HTTPS URL of the target resource.
        chunk_size: Size of each cache chunk in bytes. (Ideally close to page size or hardware cache size)
        chunk_max_count: Maximum number of chunks to keep in the cache (consider SDRAM available to process).
        session: An optional ``requests.Session`` to use for HTTP calls.
            A new session is created when this is ``None``.

    Raises:
        Exception: If Range requests are not supported and the file is larger
            than the total cache capacity.
    """

    # TODO FOR DOCS: Does it work even when file does not fit in cache?

    # ~ 4MiB
    CHUNK_SIZE = 4096 * 256
    # Max Chunks
    MAX_CHUNKS = 1024


    def __init__(
        self, url: str, chunk_size: int = CHUNK_SIZE, chunk_max_count: int = MAX_CHUNKS, session: Optional[Any] = None
    ) -> None:

        # ** If we're in a situation where we're requesting a file from a    **
        # ** remote resource that does not support Range, we might as well   **
        # ** download the whole thing and operate on it as a file. Any       **
        # ** realistic situation where the file is too big for memory, we'll **
        # ** not want to continually download the file when we don't have    **
        # ** the space we need in cache!                                     **

        # Detect the above scenario by fetching length and first chunk.
        if session is None:
            import requests

            session = requests.Session()
        self._session = session
        response = self._session.head(url)
        response.raise_for_status()
        self.length = int(response.headers["Content-Length"])
        self._supports_ranges = response.headers.get("Accept-Ranges", "none").lower() == "bytes"

        # Kept for XML export (Plan 2 §5): enough to re-open and verify the resource.
        self.url = url
        self.chunk_size = chunk_size
        self.chunk_max_count = chunk_max_count
        self.etag: Optional[str] = response.headers.get("ETag")
        self.last_modified: Optional[str] = response.headers.get("Last-Modified")

        if not self._supports_ranges and self.length > chunk_size * chunk_max_count:
            raise Exception("CAUTION: No ranged queries on server and target to large for cache.")

        self.httpdata = _HttpCachedData(
            url, chunk_size=chunk_size, chunk_max_count=chunk_max_count, session=self._session
        )


    # Read data ahead without progressing cursor.
    def peek(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes at the cursor's position via the chunk cache.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        return self.httpdata._read(cursor.tell(), length)


'''
class HttpRangeData(Data):
    """``Data`` backend that issues a fresh HTTP Range request for every read.

    Simple but slow: each ``peek`` translates directly into one HTTP request
    with a ``Range`` header.  There is no caching, so sequential access
    patterns incur one round-trip per read.  Prefer ``HttpCachedData`` for
    any non-trivial use.

    Args:
        url: The full HTTP/HTTPS URL of the target resource.

    Raises:
        ValueError: If ``url`` is empty or ``None``.
    """

    def __init__(self, url: Optional[str] = None) -> None:
        if not url:
            raise ValueError("url must be a string that points to a valid url")
        self._url = url
        # ! requests undefined
        self._session = requests.Session()
        #self._session.verify = "/path/to/ca-bundle.crt"
        #self._session.verify = False
        #self._session.cert = ("/path/to/client.crt", "/path/to/client.key")
        #self._session.headers["Authorization"] = "Bearer <token>"

        self.length = self._load_length()


    def _load_length(self) -> int:
        """Fetch the ``Content-Length`` of the remote data via an HTTP HEAD request.

        Returns:
            The size of the remote resource in bytes.

        Raises:
            ValueError: If the server does not return a ``Content-Length`` header.
        """
        response = self._session.head(self._url)
        # TODO: Determine how to handle exceptions.
        response.raise_for_status()

        content_length = response.headers.get("Content-Length")
        if content_length is None:
            raise ValueError("Server did not return a Content-Length header.")

        return int(content_length)

    # Read data ahead without progressing cursor.
    def peek(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes at the cursor's position via an HTTP Range request.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.

        Raises:
            IOError: If the server returns an unexpected HTTP status code.
        """
        if length <= 0:
            return b""

        start = cursor.tell()
        end = start + length - 1
        headers = {"Range": f"bytes={start}-{end}"}

        response = self._session.get(self._url, headers=headers)
        response.raise_for_status()

        if response.status_code == 206:
            return response.content

        if response.status_code == 200:
            # TODO: Cache our content.
            # ! Being dumb and throwing away content.
            return response.content[start:start+length]
        raise IOError(f"Range request failed with status {response.status_code}")

    # Progress cursor without reading (no copy).
    def seek(self, cursor: Cursor) -> int:
        """HTTP Range requests are stateless, so no sync is needed. (i.e. its a no op.)

        Args:
            cursor: The ``Cursor`` whose position to return.

        Returns:
            The cursor's current byte offset.
        """
        # TODO: Consider calling super().seek(cursor) to make clear we're doing nothing?
        return cursor.tell()

    # Read the data.
    def read(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Max number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        return self.peek(cursor, length)
'''

'''
  TODO: Consider an architecture that allows stacking Data objects?
  Encodings: Utf8Data, Utf16Data, GzipData

  Utf8Data/Utf16Data should take a FileData or ByteIoData. Because
  Utf8 is not byte for byte, seeking is a challenge. A seek in utf8
  is based on glyphs whereas a seek on FileData is based on byte offset.

  To seek forward, we must read the FileData and periodically align
  Utf8 offset to byte offset. This will allow seeking backward to a
  sort of "keyframe" and then going forward to the exact offset.

  Performing the tracking of the keyframes depends on the available
  memory:
              1,048,576 -   1 MiB - @ 4MB =>
              4,194,304 -   4 MiB -
          1,073,741,824 -   1 GiB -
        549,755,813,888 - 512 GiB -
    281,474,976,710,656 - 256 TiB - @ 4MB => 536,870,912 (512MiB)

  To enable parsing of large file sizes, a tree can be used with larger keyframes and then a cache can be used for the lower key frame tracking.


  4,096 * 1024 => 4m,194k,304
  4,194,304 * 1024 => 4g,294m,967k,296
  4,294,967,296 * 1024 => 4t,398g,046m,511k,104 -> 4TB
  4,398,046,511,104 * 1024 => 4p,503t,599g,627m,370k,496


'''


# Data manages mmap and fobj. Cursor does not manage mmap or fobj.
class FileData(Data):
    """``Data`` backend that reads from a local file via a buffer.

    Opens the file in binary read mode and uses ``seek()`` + ``read()`` syscalls
    for each access.  The file object is kept open for the lifetime of the
    instance (shared with all associated ``Reader``s).

    Args:
        path: Absolute or relative path to the file to read.

    Raises:
        ValueError: If ``path`` is empty, ``None``, or does not exist.
    """


    def __init__(self, path: Optional[str] = None) -> None:
        if not path or not os.path.exists(path):
            raise ValueError("path must be a string that points to a valid file path")
        self._path = path

        self.length = None
        self._fobj = open(path, "rb")

        fd = self._fobj.fileno()
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            self.length = st.st_size


    def path(self) -> str:
        """Return the path this data was opened from."""
        return self._path


    def data_extent(self, offset: int) -> Optional[tuple]:
        found = self._file_extent(self._fobj.fileno(), offset)
        size = os.fstat(self._fobj.fileno()).st_size
        if found != (0, size):
            # A sparse file may get its holes filled: drop bytes buffered from one
            # (a seek far outside the buffer discards it).
            self._fobj.seek(size + (1 << 24), os.SEEK_SET)
        return found


    # Read data ahead without progressing cursor.
    def peek(self, cursor: Cursor, length: int) -> bytes:
        """Seek the file to the cursor's position and read ``length`` bytes.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        self._fobj.seek(cursor.tell(), os.SEEK_SET)
        return self._fobj.read(length)


    # Progress cursor without reading (no copy).
    def seek(self, cursor: Cursor) -> int:
        """Update file descriptor to the cursor's byte offset.

        Args:
            cursor: The ``Cursor`` whose offset to apply.

        Returns:
            The cursor's current byte offset.
        """
        self._fobj.seek(cursor.tell(), os.SEEK_SET)
        return cursor.tell()


    # Read the data.
    def read(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Max number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        self.seek(cursor)
        return self._fobj.read(length)


class LazyFileData(Data):
    """``Data`` for a local file that is opened on first access (PLAN-scanner §5.2).

    ``length`` comes from ``stat``; no file descriptor is held until bytes are
    read. Open files are kept in a process-wide LRU of ``MAX_OPEN`` handles and
    the least recently used is closed when the limit is reached, so a scan of
    very many files never holds very many descriptors.

    Args:
        path: Path of an existing regular file.

    Raises:
        ValueError: If ``path`` does not name a regular file.
    """

    MAX_OPEN = 64
    _open: "OrderedDict[int, LazyFileData]" = OrderedDict()


    def __init__(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            raise ValueError("path must be a string that points to a regular file")
        self._path = path
        self.length = os.stat(path).st_size
        self._fobj: Optional[Any] = None


    def path(self) -> str:
        """Return the path this data reads from."""
        return self._path


    def is_open(self) -> bool:
        return self._fobj is not None


    def _file(self) -> Any:
        lru = LazyFileData._open
        if self._fobj is None:
            while len(lru) >= max(1, LazyFileData.MAX_OPEN):
                _, oldest = lru.popitem(last=False)
                oldest._close()
            self._fobj = open(self._path, "rb")
            lru[id(self)] = self
        else:
            lru.move_to_end(id(self))
        return self._fobj


    def _close(self) -> None:
        if self._fobj is not None:
            self._fobj.close()
            self._fobj = None


    def close(self) -> None:
        """Close the file (it reopens on the next read)."""
        LazyFileData._open.pop(id(self), None)
        self._close()


    @classmethod
    def close_all(cls) -> None:
        """Close every open lazy file."""
        while cls._open:
            _, data = cls._open.popitem()
            data._close()


    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


    def data_extent(self, offset: int) -> Optional[tuple]:
        fobj = self._file()
        found = self._file_extent(fobj.fileno(), offset)
        size = os.fstat(fobj.fileno()).st_size
        if found != (0, size):
            fobj.seek(size + (1 << 24), os.SEEK_SET)  # as FileData.data_extent
        return found


    def peek(self, cursor: Cursor, length: int) -> bytes:
        fobj = self._file()
        fobj.seek(cursor.tell(), os.SEEK_SET)
        return fobj.read(length)


    def seek(self, cursor: Cursor) -> int:
        return cursor.tell()


    def read(self, cursor: Cursor, length: int) -> bytes:
        return self.peek(cursor, length)


# Data manages mmap and fobj. Cursor does not manage mmap or fobj.
class FileMmapData(Data):
    """``Data`` backend that memory-maps a local file for zero-copy access.

    Uses ``mmap`` and a ``memoryview`` overlay so that slice operations
    return a ``memoryview`` without copying bytes.  This is the fastest
    backend for local files when random access patterns are common.

    Note: Untested in production use. (Unused/Legacy)

    Args:
        path: Absolute or relative path to the file to map.

    Raises:
        ValueError: If ``path`` is empty, ``None``, or does not exist.
        Exception: If ``mmap`` is not available on the platform.
    """


    def __init__(self, path: Optional[str] = None) -> None:
        from thirdparty.pparse.utils import mmap, has_mmap

        if not path or not os.path.exists(path):
            raise ValueError("path must be a string that points to a valid file path")
        self._path = path

        self.length = None
        self._fobj = open(path, "rb")
        self._load_length()

        # Mmap, if available.
        if not has_mmap():
            raise Exception("No mmap available.")

        self._mmap = mmap.mmap(self._fobj.fileno(), 0, access=mmap.ACCESS_READ)
        self._mem = memoryview(self._mmap)


    def path(self) -> str:
        """Return the path this data was opened from."""
        return self._path


    def _load_length(self) -> None:
        """Populate ``self.length`` from the file's ``stat`` size.

        Note: The recorded size is only accurate at open time; it will not
        reflect subsequent truncations or appends.
        """
        # TODO: This size is only relevant if the size doesn't change.
        fd = self._fobj.fileno()
        st = os.fstat(fd)

        if stat.S_ISREG(st.st_mode):
            self.length = st.st_size


    def data_extent(self, offset: int) -> Optional[tuple]:
        return self._file_extent(self._fobj.fileno(), offset)


    # Read data ahead without progressing cursor.
    def peek(self, cursor: Cursor, length: int) -> memoryview:
        """Return a zero-copy ``memoryview`` slice at the cursor's position.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to expose.

        Returns:
            A ``memoryview`` over the requested byte range.
        """
        off = cursor.tell()
        return self._mem[off : off + length]


    # Progress cursor without reading (no copy).
    def seek(self, cursor: Cursor) -> int:
        """No-op seek — mmap access is always random, so no pointer sync is needed.

        Args:
            cursor: The ``Cursor`` whose position to return.

        Returns:
            The cursor's current byte offset.
        """
        # Noop for mmap.
        return cursor.tell()


    # Read the data.
    def read(self, cursor: Cursor, length: int, mode: Any = None) -> memoryview:
        """Return a zero-copy ``memoryview`` slice at the cursor's position.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to expose.
            mode: Unused; present for interface compatibility.

        Returns:
            A ``memoryview`` over the requested byte range.
        """
        off = cursor.tell()
        return self._mem[off : off + length]


# When working with data that is already (reasonably) in memory, we may want to use it as a
# data source. Having that use case in its own class permits us to handle that without extra
# conditions. Mostly the same as FileData, but understood to be in memory.
#
# Real World Use Case: File-format is a ZIP and the header is a file in the ZIP.
#
class BytesIoData(Data):
    """``Data`` backend backed by an in-memory ``io.BytesIO`` buffer.

    Useful when the raw bytes are already in memory, e.g. when a file inside
    a ZIP archive has been decompressed into a buffer and needs to be parsed
    as its own extraction.

    Args:
        bytes_io: The ``BytesIO`` buffer to read from.

    Raises:
        ValueError: If ``bytes_io`` is ``None`` or is not a ``BytesIO`` instance.
    """


    def __init__(self, bytes_io: Optional[io.BytesIO] = None) -> None:
        if not bytes_io or not isinstance(bytes_io, io.BytesIO):
            raise ValueError("bytes_io must be io.BytesIO and not be None")

        self._bytes_io = bytes_io
        self.length = len(self._bytes_io.getbuffer())


    def buffer(self) -> io.BytesIO:
        """Return the ``BytesIO`` buffer backing this data."""
        return self._bytes_io


    def _load_length(self) -> None:
        """``BytesIO`` length is read eagerly in ``__init__``."""
        pass


    # Create a cursor, like a logical file descriptor.
    def open(self, offset: int = 0) -> Cursor:
        """Return a new ``Cursor`` into this buffer at ``offset``.

        Args:
            offset: Initial byte offset for the cursor.

        Returns:
            A ``Cursor`` positioned at ``offset``.
        """
        return Cursor(self, offset)


    # Read data ahead without progressing cursor.
    def peek(self, cursor: Cursor, length: int) -> bytes:
        """Seek the buffer to the cursor's position and read ``length`` bytes.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        self._bytes_io.seek(cursor.tell(), os.SEEK_SET)
        return self._bytes_io.read(length)


    # Progress cursor without reading (no copy).
    def seek(self, cursor: Cursor) -> int:
        """Update ``BytesIO`` internal position to the cursor's byte offset.

        Args:
            cursor: The ``Cursor`` whose offset to apply.

        Returns:
            The cursor's current byte offset.
        """
        self._bytes_io.seek(cursor.tell(), os.SEEK_SET)
        return cursor.tell()


    # Read the data.
    def read(self, cursor: Cursor, length: int) -> bytes:
        """Read ``length`` bytes.

        Args:
            cursor: The ``Cursor`` indicating where to read from.
            length: Max number of bytes to read.

        Returns:
            Up to ``length`` bytes of data.
        """
        self.seek(cursor)
        return self._bytes_io.read(length)


def _transform_depth(data: Any) -> int:
    """Derived streams in ``data``'s source chain (``data`` included)."""
    depth = 0
    while data is not None:
        if isinstance(data, DerivedData):
            depth += 1
        data = getattr(data, "source", None)
    return depth


class DerivedData(Data):
    """``Data`` whose bytes are computed lazily from a window of another ``Data``.

    Used for extractions with ``Derived`` provenance (e.g. a zip member, a
    gunzipped payload): nothing is read or computed until the first access, and
    memory stays bounded.

    - ``stored``: reads go straight to the source (no copy).
    - known ``length`` up to ``BUFFER_MAX`` bytes: decoded once into a buffer,
      checked against ``crc32``.
    - larger outputs, and outputs whose length is not known yet: *windowed*.
      Output is decoded on demand into a sliding window of about ``WINDOW``
      bytes. For ``checkpointable`` codecs a decoder checkpoint is kept every
      ``CHECKPOINT`` bytes of output so any offset can be reached again without
      starting over; other codecs restart from the beginning on a backward seek.
      ``crc32`` is checked when the whole output is decoded in one forward pass.

    **Pending length** (``length=None``, PLAN-checkpoints-1 §5): the output size
    is unknown until the stream ends (zlib fields, multi-member gzip, bzip2, ...).
    Reads beyond the output decoded so far decode further. A read that needs
    more source bytes than are available *now* raises ``EndOfDataException``;
    when the stream ends, ``length`` is set and later reads are short reads.
    ``known_length()`` is the output decoded so far; ``resolve()`` decodes to the
    end.

    Args:
        source: The ``Data`` holding the source bytes.
        recipe: A codec name (``"zip-inflate"``, ``"gzip"``, ...).
        offset: Absolute offset of the source window in ``source``.
        source_length: Number of source bytes, or ``None`` for "to the end of ``source``"
            (a payload of a payload: the source's own length is still pending).
        length: Number of derived bytes, or ``None`` when not known yet.
        crc32: Expected CRC32 of the derived bytes.
        inline: The derived bytes, when an XML document embedded them.

    Raises:
        ValueError: If inline bytes do not match ``length``/``crc32``, or a
            pending length is given for a codec without a streaming decoder.
    """

    BUFFER_MAX = 64 << 20
    WINDOW = 16 << 20
    CHECKPOINT = 8 << 20
    IN_CHUNK = 1 << 20
    JUMP = 64 << 10  # a forward read restores at a later point when that skips more than this


    def __init__(
        self,
        source: Data,
        recipe: str,
        offset: int,
        source_length: Optional[int],
        length: Optional[int],
        crc32: Optional[int] = None,
        inline: Optional[bytes] = None,
        index: Any = None,
        policy: Any = None,
        params: Optional[dict] = None,
    ) -> None:
        self.source = source
        self.params = params  # codec parameters (a parametric codec such as ``7z-folder``)
        from .checkpoints import CODECS, CheckpointIndex, default_policy
        from .codecs import codec as get_codec

        self.recipe = recipe
        self.codec = get_codec(recipe)
        if policy is None:
            policy = default_policy()
            if index is not None and index.persist and index.policy is not None:
                policy = index.policy  # a loaded index keeps the policy it was walked with
        self.policy = policy
        if index is None and self.codec.name in CODECS:
            index = CheckpointIndex(self.codec.name, self.policy.spacing)
        if index is not None and policy.persist:
            index.persist, index.policy = True, policy
        self.index = index
        self.depth = 1 + _transform_depth(source)
        if self.depth > policy.max_transform_depth:
            raise UnsupportedFormatException(
                f"transform depth limit: {self.depth} nested derived streams (max {policy.max_transform_depth})"
            )
        self._repeat_key: Any = None  # (sha256 of the first input bytes, input length), set on first decode
        self._stats = dict.fromkeys(
            ("decoded", "read", "walked", "restores", "persistent_restores", "windows", "spills", "verify_failures",
             "restore_failures"),
            0,
        )
        self.offset = offset
        self.source_length = source_length
        if length is None and self.codec.name == "stored" and source_length is not None:
            length = source_length
        if length is None and not self.codec.streamable:
            raise ValueError(f"codec {self.codec.name!r} cannot decode an output of pending length")
        self.length: Optional[int] = length
        self.source_used: Optional[int] = None  # source bytes the stream took, once a single-stream decode ends
        self.crc32 = crc32
        self._buffer: Optional[io.BytesIO] = None
        self._stream: Optional[_DecodeWindow] = None
        if inline is not None:
            if length is None:
                raise ValueError("inline derived data needs a known length")
            self._buffer = io.BytesIO(self._checked(inline))


    @property
    def complete(self) -> bool:
        """Whether the output length is known."""
        return self.length is not None


    def known_length(self) -> int:
        """Return the output length if known, else the number of bytes decoded so far."""
        if self.length is not None:
            return self.length
        return self._stream.out_pos if self._stream is not None else 0


    def resolve(self) -> int:
        """Decode to the end of the stream if needed and return the output length.

        Raises:
            EndOfDataException: If the source does not hold the whole stream yet.
        """
        if self.length is None:
            stream = self._window()
            while self.length is None:
                stream.get(stream.out_pos, stream.out_pos + self.IN_CHUNK)
        return self.length


    def new_decoder(self) -> Any:
        """A fresh streaming decoder for this data (with its codec parameters, if any)."""
        from .checkpoints import BLOCK_CODECS

        if self.codec.name in BLOCK_CODECS and (self.policy.persist or (self.index is not None and self.index.checkpoints)):
            return self.codec.new_block_decoder()  # reports block starts: the checkpoints
        return self.codec.new_decoder(self.params) if self.codec.parametric else self.codec.new_decoder()


    def source_size(self) -> Optional[int]:
        """Number of source bytes, or ``None`` while it is not known (open source window)."""
        if self.source_length is not None:
            return self.source_length
        total = getattr(self.source, "length", None)
        if total is None or getattr(self.source, "complete", True) is False:
            return None  # pending, or a SplicedData that may still grow
        return max(0, total - self.offset)


    def _completed(self, length: int) -> None:
        """Called by the decode window when a pending-length stream ends."""
        self.length = length


    def _checked(self, data: bytes) -> bytes:
        import zlib

        if len(data) != self.length:
            raise ValueError(f"derived data is {len(data)} bytes; expected {self.length}")
        if self.crc32 is not None and zlib.crc32(data) & 0xFFFFFFFF != self.crc32:
            raise ValueError(f"derived data crc32 {zlib.crc32(data) & 0xFFFFFFFF:#x} != {self.crc32:#x}")
        return data


    def is_materialized(self) -> bool:
        """Return whether the derived bytes are held in memory as one buffer."""
        return self._buffer is not None


    @property
    def windowed(self) -> bool:
        """Whether reads use the bounded decode window instead of a full buffer."""
        if self._buffer is not None or not self.codec.streamable:
            return False
        if self.length is None or self._stream is not None or self.source_size() is None:
            return True
        if self.index is not None and (self.index.checkpoints or len(self.index.members) > 1 or self.policy.persist):
            return True  # restore points to use, or to make (only the windowed path walks the stream)
        return self.length > self.BUFFER_MAX


    def buffer(self) -> io.BytesIO:
        """Return all derived bytes as one buffer, computing (and verifying) them on first use."""
        if self._buffer is None:
            length = self.resolve()
            from .memory import admit

            size = self.source_size()
            assert size is not None  # windowed() otherwise
            admit(length + size, f"{self.recipe} buffer")
            raw = self.source.open(self.offset).peek(size)
            if len(raw) < size:
                # Truncated source: a cut between members would otherwise decode "cleanly" to less.
                raise EndOfDataException(
                    f"{self.recipe} source has no more data yet",
                    offset=self.offset + len(raw),
                    needed=size,
                    available=len(raw),
                )
            self.check_repeat()
            self.check_ratio(length, size)
            whole = self.codec.decompress(raw, self.params) if self.codec.parametric else self.codec.decompress(raw)
            self._buffer = io.BytesIO(self._checked(whole))
            self._stats["read"] += len(raw)
            self._stats["decoded"] += len(whole)
        return self._buffer


    def release(self) -> None:
        """Drop computed bytes (they are recomputed on the next access); the checkpoint index is kept."""
        self.checkpoint_index()
        self._buffer = None
        self._stream = None


    # ----- persistent checkpoints (PLAN-checkpoints-2-deflate) -----
    def checkpoint_index(self) -> Any:
        """The ``CheckpointIndex`` (``None`` for codecs without one), with its frontier brought up to date."""
        if self.index is not None and self._stream is not None:
            cp = self._stream.frontier()
            if cp is not None:
                self.index.set_frontier(cp)
        return self.index


    def add_member_start(self, member: int, in_byte: int, out: int) -> None:
        """Register a gzip member start (relative to the source window) as a free checkpoint."""
        if self.index is not None:
            self.index.add_member(member, in_byte, out)


    def pin(self, out: int) -> None:
        """Ensure a windowed checkpoint at the last usable block boundary at or before ``out``.

        If the walk has not reached ``out`` yet, the window is taken when it passes;
        otherwise the stream is decoded from the previous restore point up to that
        boundary. Needs ``policy.persist`` (only a walked stream knows its boundaries).
        """
        idx = self.index
        if idx is None or not self.policy.persist or idx.blockwise:
            return  # (block codecs: every block start is a checkpoint already)
        if not idx.complete and idx.walked_to() <= out:
            idx.pin_targets.add(out)
            return
        stream = self._window()
        i = idx.last_boundary_at_or_before(out)
        if i < 0:
            return  # the stream start is the checkpoint
        in_bit, b_out = idx.boundaries[i]
        cp = idx.windowed_at(in_bit)
        if cp is not None:
            if not cp.pinned:
                idx.add_checkpoint(type(cp)(cp.in_bit, cp.out, cp.window, cp.verify, cp.verify_len, cp.extra, True))
            return
        from .checkpoints import VERIFY_LEN
        from thirdparty.pparse.codecs.deflate.walk import WINDOW

        stream._wanted.add(in_bit)
        stream._restore(max(0, b_out - WINDOW))
        stream.get(max(0, b_out - WINDOW), b_out + VERIFY_LEN)


    def stats(self) -> dict:
        """Counters: output ``decoded``, source bytes ``read`` and ``walked``, ``restores`` (all,
        and ``persistent_restores``), ``windows`` taken, ``spills``, ``verify_failures``."""
        return dict(self._stats)


    def _window(self) -> _DecodeWindow:
        if self._stream is None:
            from .memory import admit

            self.check_repeat()
            admit(self.WINDOW + self.IN_CHUNK, f"{self.recipe} decode window")
            self._stream = _DecodeWindow(self)
        return self._stream


    # ----- safety (PLAN-checkpoints-3-paths §6) -----
    def repeat_key(self) -> Any:
        """``(sha256 of the first 64 KiB of input, input length)``; ``None`` while the input is not there."""
        if self._repeat_key is None:
            import hashlib

            from .checkpoints import REPEAT_PREFIX

            size = self.source_size()
            want = REPEAT_PREFIX if size is None else min(REPEAT_PREFIX, size)
            try:
                head = bytes(self.source.open(self.offset).peek(want))
            except EndOfDataException:
                return None
            if len(head) < want:
                return None
            self._repeat_key = (hashlib.sha256(head).digest(), size)
        return self._repeat_key


    def check_repeat(self) -> None:
        """Refuse a transform whose input equals an enclosing transform's (a self-reproducing archive)."""
        if not self.policy.repeat_check:
            return
        key = self.repeat_key()
        if key is None:
            return
        source = self.source
        while source is not None:
            if isinstance(source, DerivedData) and source.repeat_key() == key:
                raise UnsupportedFormatException(
                    f"repeated transform: {self.recipe} input equals an enclosing {source.recipe} input "
                    "(self-reproducing archive?)"
                )
            source = getattr(source, "source", None)


    def check_ratio(self, out_bytes: int, in_bytes: int) -> None:
        """Stop when the output/input ratio exceeds the codec's limit (after ``ratio_grace``)."""
        limit = self.policy.ratio_limit(self.codec.name)
        if limit is None or out_bytes <= self.policy.ratio_grace:
            return
        if out_bytes > limit * max(1, in_bytes):
            raise UnsupportedFormatException(
                f"suspected compression bomb: {self.recipe} made {out_bytes} bytes from {in_bytes} "
                f"(more than {limit}:1)"
            )


    def _bytes_at(self, start: int, length: int) -> bytes:
        end = start + length if self.length is None else min(start + length, self.length)
        if start >= end:
            return b""
        if self._buffer is None and self.codec.name == "stored":
            return self.source.open(self.offset + start).peek(end - start)
        if self.windowed:
            return self._window().get(start, end)
        return bytes(self.buffer().getbuffer()[start:end])


    def peek(self, cursor: Cursor, length: int) -> bytes:
        return self._bytes_at(cursor.tell(), length)


    def seek(self, cursor: Cursor) -> int:
        return cursor.tell()


    def read(self, cursor: Cursor, length: int) -> bytes:
        return self.peek(cursor, length)


class SplicedData(Data):
    """``Data`` that concatenates pieces of a parent ``Data`` and zero-filled holes.

    Each piece is either ``(DATA, offset, length)``, a window of ``source``, or
    ``(ZERO, 0, length)``, a hole that reads as zero bytes and costs no memory
    until read. The piece list may grow while the parent parse runs (PNG chunks,
    tar sparse maps); until ``finalize()`` a read past the known pieces raises
    ``EndOfDataException`` ("no more *now*"), and afterwards it is a short read.

    Args:
        source: The parent ``Data`` that data pieces point into (may be ``None``
            for an all-zero stream).
        pieces: Initial ``(kind, offset, length)`` pieces.
        complete: Whether no more pieces will be added.
    """

    DATA = 0
    ZERO = 1


    def __init__(self, source: Optional[Data] = None, pieces: Optional[list] = None, complete: bool = False) -> None:
        self.source = source
        self.pieces: list = []
        self._starts: list = []
        self.length = 0
        self.complete = False
        for kind, offset, length in pieces or []:
            self._add(kind, offset, length)
        self.complete = complete


    def _add(self, kind: int, offset: int, length: int) -> None:
        if self.complete:
            raise ValueError("cannot add pieces to a finalized SplicedData")
        if kind not in (self.DATA, self.ZERO) or offset < 0 or length < 0:
            raise ValueError(f"bad splice piece {(kind, offset, length)!r}")
        if kind == self.DATA and self.source is None:
            raise ValueError("data piece needs a source")
        if length == 0:
            return
        if kind == self.ZERO:
            offset = 0
        last = self.pieces[-1] if self.pieces else None
        if last is not None and last[0] == kind and (kind == self.ZERO or last[1] + last[2] == offset):
            self.pieces[-1] = (kind, last[1], last[2] + length)  # coalesce neighbours
        else:
            self._starts.append(self.length)
            self.pieces.append((kind, offset, length))
        self.length += length


    def add(self, offset: int, length: int) -> None:
        """Append a window of the source."""
        self._add(self.DATA, offset, length)


    def add_zeros(self, length: int) -> None:
        """Append a hole of ``length`` zero bytes."""
        self._add(self.ZERO, 0, length)


    def finalize(self) -> None:
        """Declare that no more pieces will be added; ``length`` is now final."""
        self.complete = True


    def peek(self, cursor: Cursor, length: int) -> bytes:
        import bisect

        start = cursor.tell()
        end = start + length
        if not self.complete and end > self.length:
            raise EndOfDataException(
                "Not enough data in spliced data", offset=start, needed=length, available=max(0, self.length - start)
            )
        end = min(end, self.length)
        out = bytearray()
        pos = start
        i = bisect.bisect_right(self._starts, pos) - 1 if self.pieces else 0
        while pos < end and 0 <= i < len(self.pieces):
            kind, offset, plen = self.pieces[i]
            into = pos - self._starts[i]
            n = min(plen - into, end - pos)
            if kind == self.ZERO:
                out += bytes(n)
            else:
                chunk = self.source.open(offset + into).peek(n)  # type: ignore[union-attr]
                if len(chunk) < n:
                    raise EndOfDataException(
                        "Not enough source data for spliced piece", offset=offset + into, needed=n, available=len(chunk)
                    )
                out += chunk
            pos += n
            i += 1
        return bytes(out)


    def seek(self, cursor: Cursor) -> int:
        return cursor.tell()


    def read(self, cursor: Cursor, length: int) -> bytes:
        return self.peek(cursor, length)


class _VerifyFailed(Exception):
    """A persistent checkpoint's ``verify`` did not match; it has been discarded."""


class _DecodeWindow:
    """Bounded random access into a derived stream (see ``DerivedData``).

    Restore points are the in-session checkpoints (decoder ``copy()`` objects
    every ``CHECKPOINT`` bytes of output) and, for DEFLATE-family codecs, the
    persistent ``CheckpointIndex`` of the data (windows, gzip member starts,
    the frontier). With ``policy.persist`` a ``WalkDriver`` walks the input in
    step with decoding, and windows are taken at spacing marks and pins.
    """


    def __init__(self, data: DerivedData) -> None:
        self.data = data
        self.checkpointable = data.codec.checkpointable
        # (out_pos, in_pos, decoder copy or None for a fresh decoder, pending input)
        self.checkpoints: list = [(0, 0, None, b"")]
        self.index = data.index
        self.driver: Any = None
        self._wanted: set = set()  # in_bits of boundaries whose window must be taken (pins)
        self._last_boundary: Optional[tuple] = None  # last boundary passed whose window was in reach
        self._active: Any = None  # the persistent checkpoint the current decoder was restored from
        self._last_block: Any = None  # the last block start a block decoder reported
        self._reset_to(0, 0, None, b"")
        if self.index is not None and data.policy.persist and not self.index.blockwise:
            from .checkpoints import WalkDriver

            start = self.index.frontier
            self.driver = WalkDriver(data.codec.name) if start is None else WalkDriver.from_checkpoint(data.codec.name, start)


    def _reset_to(self, out_pos: int, in_pos: int, dec: Any, pending: bytes) -> None:
        self.dec = dec.copy() if dec is not None else self.data.new_decoder()
        if dec is None:
            self._active = None
        self._set_position(out_pos, in_pos, pending)
        self.crc: Optional[int] = 0 if out_pos == 0 else None


    def _set_position(self, out_pos: int, in_pos: int, pending: bytes) -> None:
        self.out_pos = out_pos
        self.in_pos = in_pos
        self.pending = pending
        self.ended = False
        self.flushed = False
        self.win = bytearray()
        self.win_start = out_pos
        self.crc = None
        self.last_checkpoint = out_pos
        self._verify: Any = None
        self._bcur = self.index.boundaries_from(out_pos) if self.index is not None else 0
        if out_pos:
            self.data._stats["restores"] += 1


    def _restore_persistent(self, cp: Any) -> None:
        from .checkpoints import restore_decoder

        self.dec = restore_decoder(self.data.codec.name, cp, self.index)
        self._active = cp
        self._set_position(cp.out, cp.in_bit // 8, b"")
        self._verify = cp if cp.verify_len else None
        self.data._stats["persistent_restores"] += 1


    def _restore(self, start: int, after: Optional[int] = None) -> None:
        """Restore at the closest point at or before ``start`` (and after ``after``, if given)."""
        lo = -1 if after is None else after
        session = [cp for cp in self.checkpoints if lo < cp[0] <= start]
        best = max(session, key=lambda cp: cp[0]) if session else None
        persistent = None
        if self.index is not None:
            points = [p for p in self.index.restore_points() if lo < p.out <= start]
            persistent = max(points, key=lambda p: p.out) if points else None
        if persistent is not None and (best is None or persistent.out > best[0]):
            self._restore_persistent(persistent)
        elif best is not None:
            self._reset_to(*best)


    def _input(self) -> Optional[bytes]:
        """Return the next input for the decoder, or ``None`` when the source window is used up."""
        if self.pending:
            chunk, self.pending = self.pending, b""
            return chunk
        if not getattr(self.dec, "needs_input", True):
            return b""  # drain output the decoder is holding
        data = self.data
        total = data.source_size()
        size = DerivedData.IN_CHUNK if total is None else min(DerivedData.IN_CHUNK, total - self.in_pos)
        if size <= 0:
            return None
        if total is None and isinstance(data.source, SplicedData):
            size = min(size, data.source.length - data.offset - self.in_pos)  # only the pieces known so far
            if size <= 0:
                raise EndOfDataException(
                    f"{data.recipe} input pieces end here for now", offset=data.offset + self.in_pos, needed=1, available=0
                )
        chunk = data.source.open(data.offset + self.in_pos).peek(size)
        if not chunk:
            total = data.source_size()  # an open source window learns its end when its source does
            if total is not None and self.in_pos >= total:
                return None
            raise EndOfDataException(
                f"{data.recipe} source has no more data yet",
                offset=data.offset + self.in_pos,
                needed=size,
                available=0,
            )
        self._walk(chunk, self.in_pos)
        self.in_pos += len(chunk)
        data._stats["read"] += len(chunk)
        return chunk


    # ----- persistent checkpoints -----
    def _walk(self, chunk: bytes, start: int) -> None:
        if self.driver is None:
            return
        try:
            bounds, members = self.driver.feed(chunk, start)
        except (UnsupportedFormatException, ValueError) as e:
            import logging

            logging.getLogger(__name__).debug("checkpoint walk stopped: %s", e)
            self.driver = None
            return
        self.data._stats["walked"] = self.driver.walked
        for i, byte, out in members:
            self.index.add_member(i, byte, out)
        self.index.member_ends.update(self.driver.ends)
        for b in bounds:
            self.index.add_boundary(b.in_bit, b.out)


    def _note_blocks(self) -> None:
        """Take the block starts a block decoder reported as checkpoints (no window: a block decodes alone)."""
        starts = getattr(self.dec, "block_starts", None)
        if not starts or self.index is None:
            return
        from .checkpoints import Checkpoint

        for in_bit, out, extra, verify, verify_len in starts:
            cp = Checkpoint(in_bit, out, b"", verify, verify_len, extra)
            if self.index.windowed_at(in_bit) is None:
                self.index.add_checkpoint(cp)
                self.data._stats["windows"] += 1
            self._last_block = cp
        del starts[:]


    def _note_members(self, out_before: int) -> None:
        starts = getattr(self.dec, "member_starts", None)
        if not starts or self.index is None:
            return
        for i, rem, produced in starts:
            self.index.add_member(i, self.in_pos - rem, out_before + produced)
        del starts[:]


    def _window_ready(self, out: int) -> bool:
        from thirdparty.pparse.codecs.deflate.walk import WINDOW

        return self.win_start <= max(0, out - WINDOW)


    def _take(self, in_bit: int, out: int, pinned: bool = False) -> Any:
        """A checkpoint at a boundary whose window and verify bytes are in ``win`` (``None`` if not possible)."""
        from .checkpoints import VERIFY_LEN, Checkpoint, verify_digest
        from thirdparty.pparse.codecs.deflate.walk import WINDOW

        extra: dict = {}
        if self.data.codec.name == "gzip":
            member = self.index.member_at(in_bit)
            if member is None:
                return None
            extra = {"member": member[0], "member_out": member[2]}
        lo = max(0, out - WINDOW) - self.win_start
        n = min(VERIFY_LEN, self.out_pos - out)
        window = bytes(self.win[lo : out - self.win_start])
        check = bytes(self.win[out - self.win_start : out - self.win_start + n])
        return Checkpoint(in_bit, out, window, verify_digest(check), n, extra, pinned)


    def _process(self) -> None:
        """Take windows at spacing marks and pins for the boundaries the output has passed."""
        from .checkpoints import VERIFY_LEN, CheckpointPolicy

        idx = self.index
        if idx is None:
            return
        policy: CheckpointPolicy = self.data.policy
        limit = self.out_pos if self.ended else self.out_pos - VERIFY_LEN
        bounds = idx.boundaries
        while self._bcur < len(bounds) and bounds[self._bcur][1] <= limit:
            in_bit, out = bounds[self._bcur]
            self._bcur += 1
            if not self._window_ready(out):
                continue
            self._last_boundary = (in_bit, out)
            nxt = bounds[self._bcur][1] if self._bcur < len(bounds) else None
            for t in [t for t in idx.pin_targets if out <= t and (nxt is None and idx.complete or nxt is not None and nxt > t)]:
                idx.pin_targets.discard(t)
                self._wanted.add(in_bit)
            pinned = in_bit in self._wanted
            due = policy.persist and out > 0 and out - idx.last_window_before(out) >= idx.spacing
            if (pinned or due) and idx.windowed_at(in_bit) is None:
                self._admit_window()
                cp = self._take(in_bit, out, pinned)
                if cp is not None:
                    idx.add_checkpoint(cp)
                    self.data._stats["windows"] += 1
            self._wanted.discard(in_bit)


    def _admit_window(self) -> None:
        from thirdparty.pparse.codecs.deflate.walk import WINDOW
        from .memory import MemoryBudgetExceeded, admit

        try:
            admit(self.index.window_bytes() + WINDOW, "checkpoint windows")
        except MemoryBudgetExceeded:
            dropped = self.index.spill()
            self.data._stats["spills"] += 1
            import logging

            logging.getLogger(__name__).info("checkpoint windows spilled under memory pressure (%d dropped)", dropped)


    def frontier(self) -> Any:
        """The furthest restore point reachable now: the last exact boundary passed, or a member start."""
        idx = self.index
        if idx is None:
            return None
        if idx.blockwise:
            return self._last_block
        best = None
        if self._last_boundary is not None and self._window_ready(self._last_boundary[1]):
            best = self._take(*self._last_boundary)
        if idx.members:
            i, (byte, out) = max(idx.members.items(), key=lambda kv: (kv[1][1], kv[0]))
            if byte > 0 and (best is None or out > best.out):
                from .checkpoints import Checkpoint

                best = Checkpoint(8 * byte, out, extra={"member": i, "member_out": out, "start": True})
        return best


    def _check_verify(self) -> None:
        cp = self._verify
        if cp is None or (self.out_pos < cp.out + cp.verify_len and not self.ended):
            return
        from .checkpoints import verify_digest

        self._verify = None
        got = bytes(self.win[cp.out - self.win_start : cp.out - self.win_start + cp.verify_len])
        if verify_digest(got) != cp.verify:
            import logging

            logging.getLogger(__name__).warning(
                "%s checkpoint at output %d does not match the source (changed?); falling back", self.data.recipe, cp.out
            )
            self.index.discard(cp)
            self.data._stats["verify_failures"] += 1
            raise _VerifyFailed()


    # ----- decoding -----
    def _end(self) -> None:
        """The stream ended (decoder ``eof`` and, for multi-member codecs, no more input)."""
        data = self.data
        self.ended = True
        if data.length is None:
            data._completed(self.out_pos)
        elif self.out_pos != data.length:
            raise ValueError(f"{data.recipe} stream ended at {self.out_pos} of {data.length} bytes")
        if self.index is not None:
            self.index.complete, self.index.out_length = True, self.out_pos
        if not data.codec.multi_member:
            dec = self.dec
            if getattr(dec, "exact", True):
                # At the stream end zlib reports the leftover input as ``unused_data`` (and may repeat
                # it in ``unconsumed_tail``, which is ``pending`` here): count it once.
                data.source_used = self.in_pos - len(getattr(dec, "unused_data", b""))
            elif self.index is not None and 0 in self.index.member_ends:
                data.source_used = self.index.member_ends[0]  # bit-shifted restore: the walk knows the end


    def get(self, start: int, end: int) -> bytes:
        from .checkpoints import CheckpointError

        while True:
            try:
                return self._get(start, end)
            except _VerifyFailed:
                self._restore(start)
            except CheckpointError as e:
                if self._active is None:
                    raise UnsupportedFormatException(f"{self.data.recipe}: {e}") from None
                import logging

                logging.getLogger(__name__).info("%s checkpoint at output %d dropped: %s", self.data.recipe, self._active.out, e)
                self.index.discard(self._active)
                self.checkpoints = [cp for cp in self.checkpoints if cp[2] is None]  # copies may descend from it
                self._active = None
                self.data._stats["restore_failures"] += 1
                self._restore(start)


    def _get(self, start: int, end: int) -> bytes:
        import zlib

        if start < self.win_start:
            self._restore(start)
        elif start > self.out_pos + DerivedData.JUMP:
            self._restore(start, after=self.out_pos + DerivedData.JUMP)  # only if it saves decoding
        data = self.data
        keep = max(DerivedData.WINDOW, end - start)
        while self.out_pos < end and not self.ended:
            chunk = self._input()
            if chunk is None:
                flush = getattr(self.dec, "end_input", None)
                if flush is not None and not self.flushed:
                    self.flushed = True
                    out = flush()
                    self._note_blocks()
                    self._append(out, start, keep)
                    continue
                if self.dec.eof:
                    self._end()
                    break
                if data.length is None:
                    raise EndOfDataException(f"{data.recipe} stream ends early", offset=data.offset + self.in_pos)
                raise ValueError(f"{data.recipe} stream ended at {self.out_pos} of {data.length} bytes")
            out_before = self.out_pos
            try:
                out = self.dec.decompress(chunk, DerivedData.IN_CHUNK)
            except zlib.error as e:
                raise UnsupportedFormatException(f"corrupt {data.recipe} data ({e})") from None
            self.pending = self.dec.unconsumed_tail
            self._note_members(out_before)
            self._note_blocks()
            self._append(out, start, keep)
            if self.checkpointable and self.out_pos - self.last_checkpoint >= DerivedData.CHECKPOINT:
                if not any(cp[0] == self.out_pos for cp in self.checkpoints):
                    self.checkpoints.append((self.out_pos, self.in_pos, self.dec.copy(), self.pending))
                self.last_checkpoint = self.out_pos
            if self.dec.eof and not data.codec.multi_member:
                self._end()
        if self.ended:
            self._process()
            self._check_verify()
        if data.length is not None and self.out_pos >= data.length and self.crc is not None:
            if data.crc32 is not None and self.crc & 0xFFFFFFFF != data.crc32:
                raise ValueError(f"derived data crc32 {self.crc & 0xFFFFFFFF:#x} != {data.crc32:#x}")
            self.crc = None  # verified
        if start >= self.out_pos:
            return b""
        lo = start - self.win_start
        return bytes(self.win[lo : lo + (min(end, self.out_pos) - start)])


    def _append(self, out: bytes, start: int, keep: int) -> None:
        import zlib

        if self.crc is not None:
            self.crc = zlib.crc32(out, self.crc)
        self.win += out
        self.out_pos += len(out)
        self.data._stats["decoded"] += len(out)
        self.data.check_ratio(self.out_pos, self.in_pos - len(self.pending))
        self._check_verify()
        self._process()
        if len(self.win) > keep and self.win_start < start:
            drop = min(len(self.win) - keep, start - self.win_start)
            del self.win[:drop]
            self.win_start += drop


_InflateWindow = _DecodeWindow  # former name


