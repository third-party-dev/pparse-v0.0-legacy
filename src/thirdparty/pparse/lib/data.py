"""Data source implementations that back ``Cursor`` and ``Range`` objects."""

from __future__ import annotations

import io
import os
from collections import OrderedDict
import stat
from typing import Any, Optional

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


class DerivedData(Data):
    """``Data`` whose bytes are computed lazily from a window of another ``Data``.

    Used for extractions with ``Derived`` provenance (e.g. a zip member):
    nothing is read or computed until the first access, and memory stays bounded.

    - ``zip-stored``: reads go straight to the source (no copy).
    - ``zip-inflate`` up to ``BUFFER_MAX`` bytes: inflated once into a buffer,
      checked against ``crc32``.
    - larger ``zip-inflate``: *windowed*. Output is inflated on demand into a
      sliding window of about ``WINDOW`` bytes, with a decompressor checkpoint
      every ``CHECKPOINT`` bytes of output so any offset can be reached again
      without starting over. ``crc32`` is checked when the whole member is
      inflated in one forward pass.

    Args:
        source: The ``Data`` holding the source bytes.
        recipe: A provenance recipe (``"zip-inflate"``, ``"zip-stored"``).
        offset: Absolute offset of the source window in ``source``.
        source_length: Number of source bytes.
        length: Number of derived bytes.
        crc32: Expected CRC32 of the derived bytes.
        inline: The derived bytes, when an XML document embedded them.

    Raises:
        ValueError: If inline bytes do not match ``length``/``crc32``.
    """

    BUFFER_MAX = 64 << 20
    WINDOW = 16 << 20
    CHECKPOINT = 8 << 20
    IN_CHUNK = 1 << 20


    def __init__(
        self,
        source: Data,
        recipe: str,
        offset: int,
        source_length: int,
        length: int,
        crc32: Optional[int] = None,
        inline: Optional[bytes] = None,
    ) -> None:
        self.source = source
        self.recipe = recipe
        self.offset = offset
        self.source_length = source_length
        self.length = length
        self.crc32 = crc32
        self._buffer: Optional[io.BytesIO] = None
        self._stream: Optional[_InflateWindow] = None
        if inline is not None:
            self._buffer = io.BytesIO(self._checked(inline))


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
        """Whether reads use the bounded inflate window instead of a full buffer."""
        from .provenance import RECIPE_ZIP_INFLATE

        return self._buffer is None and self.recipe == RECIPE_ZIP_INFLATE and self.length > self.BUFFER_MAX


    def buffer(self) -> io.BytesIO:
        """Return all derived bytes as one buffer, computing (and verifying) them on first use."""
        if self._buffer is None:
            from .memory import admit
            from .provenance import apply_recipe

            admit(self.length + self.source_length, f"{self.recipe} buffer")
            raw = self.source.open(self.offset).peek(self.source_length)
            self._buffer = io.BytesIO(self._checked(apply_recipe(self.recipe, raw)))
        return self._buffer


    def release(self) -> None:
        """Drop computed bytes (they are recomputed on the next access)."""
        self._buffer = None
        self._stream = None


    def _bytes_at(self, start: int, length: int) -> bytes:
        from .provenance import RECIPE_ZIP_STORED

        end = min(start + length, self.length)
        if start >= end:
            return b""
        if self._buffer is None and self.recipe == RECIPE_ZIP_STORED:
            return self.source.open(self.offset + start).peek(end - start)
        if self.windowed:
            if self._stream is None:
                from .memory import admit

                admit(self.WINDOW + self.IN_CHUNK, "zip inflate window")
                self._stream = _InflateWindow(self)
            return self._stream.get(start, end)
        return bytes(self.buffer().getbuffer()[start:end])


    def peek(self, cursor: Cursor, length: int) -> bytes:
        return self._bytes_at(cursor.tell(), length)


    def seek(self, cursor: Cursor) -> int:
        return cursor.tell()


    def read(self, cursor: Cursor, length: int) -> bytes:
        return self.peek(cursor, length)


class _InflateWindow:
    """Bounded random access into a raw deflate stream (see ``DerivedData``)."""


    def __init__(self, data: DerivedData) -> None:
        self.data = data
        self.checkpoints: list = []  # (out_pos, in_pos, decompressor copy, pending input)
        self._reset_to(0, 0, None, b"")


    def _reset_to(self, out_pos: int, in_pos: int, dec: Any, pending: bytes) -> None:
        import zlib

        self.dec = dec.copy() if dec is not None else zlib.decompressobj(-zlib.MAX_WBITS)
        self.out_pos = out_pos
        self.in_pos = in_pos
        self.pending = pending
        self.win = bytearray()
        self.win_start = out_pos
        self.crc: Optional[int] = 0 if out_pos == 0 else None
        if out_pos == 0 and not self.checkpoints:
            self.checkpoints.append((0, 0, self.dec.copy(), b""))
        self.last_checkpoint = out_pos


    def _restore(self, start: int) -> None:
        best = max((cp for cp in self.checkpoints if cp[0] <= start), key=lambda cp: cp[0])
        self._reset_to(*best)


    def get(self, start: int, end: int) -> bytes:
        import zlib

        if start < self.win_start:
            self._restore(start)
        elif start > self.out_pos + DerivedData.CHECKPOINT:
            later = [cp for cp in self.checkpoints if self.out_pos < cp[0] <= start]
            if later:
                self._reset_to(*max(later, key=lambda cp: cp[0]))
        data = self.data
        keep = max(DerivedData.WINDOW, end - start)
        while self.out_pos < end:
            if self.pending:
                chunk, self.pending = self.pending, b""
            else:
                size = min(DerivedData.IN_CHUNK, data.source_length - self.in_pos)
                chunk = data.source.open(data.offset + self.in_pos).peek(size) if size > 0 else b""
                self.in_pos += len(chunk)
                if not chunk:
                    raise ValueError(f"deflate stream ended at {self.out_pos} of {data.length} bytes")
            out = self.dec.decompress(chunk, DerivedData.IN_CHUNK)
            self.pending = self.dec.unconsumed_tail
            if self.crc is not None:
                self.crc = zlib.crc32(out, self.crc)
            self.win += out
            self.out_pos += len(out)
            if len(self.win) > keep and self.win_start < start:
                drop = min(len(self.win) - keep, start - self.win_start)
                del self.win[:drop]
                self.win_start += drop
            if self.out_pos - self.last_checkpoint >= DerivedData.CHECKPOINT:
                if not any(cp[0] == self.out_pos for cp in self.checkpoints):
                    self.checkpoints.append((self.out_pos, self.in_pos, self.dec.copy(), self.pending))
                self.last_checkpoint = self.out_pos
            if not out and not self.pending and self.in_pos >= data.source_length:
                break
        if self.out_pos >= data.length and self.crc is not None and data.crc32 is not None:
            if self.crc & 0xFFFFFFFF != data.crc32:
                raise ValueError(f"derived data crc32 {self.crc & 0xFFFFFFFF:#x} != {data.crc32:#x}")
            self.crc = None  # verified
        lo = start - self.win_start
        return bytes(self.win[lo : lo + (min(end, self.out_pos) - start)])
