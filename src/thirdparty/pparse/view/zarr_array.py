"""Lazy fixed-width Zarr tensors and explicit missing-data states."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Mapping

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr import chunks
from thirdparty.pparse.lazy.zarr.metadata import declaration, dimensions, required_unknown

MAX_GRID = 100_000

V3_TYPES = {
    "bool": "?", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "int64": "i8", "uint64": "u8", "float16": "f2",
    "float32": "f4", "float64": "f8", "complex64": "c8", "complex128": "c16", "bfloat16": "u2",
}
READ_ERRORS = (ValueError, OSError, pparse.EndOfDataException, pparse.UnsupportedFormatException)


@dataclass(frozen=True)
class Stored:
    name: str
    size: int | None
    open: Callable[[], pparse.Range] | None
    source: dict
    extraction: pparse.Extraction | None = None


@dataclass(frozen=True)
class Chunk:
    index: tuple[int, ...]
    key: str
    status: str
    shape: tuple[int, ...]
    clipped_shape: tuple[int, ...]
    offset: int = 0
    stored_bytes: int | None = None
    reason: str | None = None


class ZarrArray:
    def __init__(self, path: str, doc: dict, values: Mapping[str, Stored], complete: bool) -> None:
        import numpy as np

        self.path, self.document = path, doc
        self.values, self.complete = values, complete
        self.shape = dimensions(doc["shape"])
        self.version = doc["zarr_format"]
        self.encoding, self.separator = chunks.key_encoding(doc, self.version)
        self.fill = doc.get("fill_value")
        self.sharding = None
        self.bf16 = False
        self.codecs: list[str] = []
        self.order = "C"
        self._indexes: dict[str, tuple[tuple[int, int], list]] = {}
        self.unsupported = None
        if self.version == 2:
            self.outer = dimensions(doc["chunks"], chunks=True)
            self.order = doc.get("order")
            if self.order not in ("C", "F"):
                raise ValueError("unsupported Zarr v2 storage order")
            if not isinstance(doc["dtype"], str):
                raise ValueError("unsupported Zarr v2 structured dtype")
            # Orbax writes bfloat16 by name in v2 metadata too (little-endian, as in v3).
            self.bf16 = doc["dtype"] == "bfloat16"
            self.dtype = np.dtype("<u2" if self.bf16 else doc["dtype"])
            if doc.get("filters"):
                self.unsupported = "unsupported Zarr v2 filters"
            compressor = doc.get("compressor")
            if compressor:
                if not isinstance(compressor, dict) or compressor.get("id") != "zstd":
                    self.unsupported = "unsupported Zarr v2 compressor"
                else:
                    self.codecs = ["zstd"]
        else:
            unknown = required_unknown(doc)
            if unknown:
                self.unsupported = "unknown required Zarr fields: " + ", ".join(unknown)
            if doc.get("storage_transformers"):
                self.unsupported = "unsupported Zarr storage transformers"
            grid_name, grid = declaration(doc["chunk_grid"])
            if grid_name != "regular":
                raise ValueError("unsupported Zarr grid extension")
            self.outer = dimensions(grid.get("chunk_shape"), chunks=True)
            dtype, _ = declaration(doc["data_type"])
            if dtype not in V3_TYPES:
                raise ValueError(f"unsupported Zarr v3 dtype {dtype!r}")
            self.bf16 = dtype == "bfloat16"
            entries = doc["codecs"]
            if len(entries) == 1 and declaration(entries[0])[0] == "sharding_indexed":
                self.sharding = chunks.Sharding(declaration(entries[0])[1], self.outer)
                endian, self.codecs = self.sharding.byte_order, self.sharding.codecs
            else:
                endian, self.codecs = chunks.pipeline(entries)
            self.dtype = np.dtype(V3_TYPES[dtype]).newbyteorder(endian)
        if self.dtype.kind not in "biufc" or self.dtype.itemsize > 16 or len(self.outer) != len(self.shape):
            raise ValueError("unsupported Zarr fixed-width dtype or inconsistent chunk rank")
        self.chunk_shape = self.sharding.inner if self.sharding is not None else self.outer
        self.grid = chunks.grid(self.shape, self.chunk_shape)
        self.stored_grid = chunks.grid(self.shape, self.outer)
        self.decoded_bytes = math.prod(self.chunk_shape) * self.dtype.itemsize
        if self.decoded_bytes > chunks.MAX_CHUNK_BYTES:
            self.unsupported = "Zarr chunk shape exceeds decoded byte limit"

    def stored_coordinate(self, key: str) -> tuple[int, ...] | None:
        prefix = self.path + "/" if self.path else ""
        if not key.startswith(prefix):
            return None
        return chunks.coordinate(key[len(prefix):], self.stored_grid, self.encoding, self.separator)

    def _key(self, index: tuple[int, ...]) -> str:
        key = chunks.key_for(index, self.encoding, self.separator)
        return f"{self.path}/{key}" if self.path else key

    def _index(self, key: str, source: Stored) -> tuple[tuple[int, int], list]:
        if key not in self._indexes:
            self._indexes[key] = self.sharding.index(source.open())
        return self._indexes[key]

    def shard_index(self, key: str) -> tuple[tuple[int, int], list]:
        if self.sharding is None or self.stored_coordinate(key) is None:
            raise ValueError("key is not a shard of this array")
        source = self.values[key]
        if source.open is None:
            raise pparse.EndOfDataException("backing shard is unavailable")
        return self._index(key, source)

    def chunk(self, index: tuple[int, ...]) -> Chunk:
        if len(index) != len(self.shape) or any(type(i) is not int or not 0 <= i < n for i, n in zip(index, self.grid)):
            raise IndexError("Zarr chunk coordinate is outside the regular grid")
        clipped = tuple(min(n - i * s, s) for i, s, n in zip(index, self.chunk_shape, self.shape))
        outer, slot = self.sharding.slot(index) if self.sharding is not None else (index, 0)
        key = self._key(outer)
        source = self.values.get(key)
        shape = (self.chunk_shape, clipped)
        if self.unsupported:
            return Chunk(index, key, "unsupported", *shape, reason=self.unsupported)
        if source is None:
            status = ("undefined" if self.fill is None else "fill") if self.complete else "incomplete"
            return Chunk(index, key, status, *shape)
        if source.open is None or source.size is None:
            return Chunk(index, key, "unavailable", *shape, stored_bytes=source.size, reason="backing value unavailable")
        if self.sharding is None:
            return Chunk(index, key, "stored", *shape, stored_bytes=source.size)
        try:
            _, pairs = self._index(key, source)
        except READ_ERRORS as error:
            status = "incomplete" if isinstance(error, pparse.EndOfDataException) else "invalid"
            return Chunk(index, key, status, *shape, reason=str(error))
        pair = pairs[slot]
        if pair is None:
            return Chunk(index, key, "undefined" if self.fill is None else "fill", *shape)
        return Chunk(index, key, "stored", *shape, offset=pair[0], stored_bytes=pair[1])

    def load_chunk(self, index: tuple[int, ...]):
        import numpy as np

        part = self.chunk(index)
        dtype = np.dtype("f4") if self.bf16 else self.dtype
        if part.status == "fill":
            return np.full(part.clipped_shape, self.fill, dtype=dtype)
        if part.status != "stored":
            message = part.reason or f"Zarr chunk {part.key!r} is {part.status}"
            if part.status in ("invalid", "unsupported"):
                raise pparse.UnsupportedFormatException(message)
            raise pparse.EndOfDataException(message)
        source = self.values[part.key]
        reader = chunks.subrange(source.open, part.offset, part.stored_bytes)
        data = chunks.decode(reader, self.decoded_bytes, self.codecs)
        result = np.frombuffer(data, dtype=self.dtype)
        if self.bf16:
            result = (result.astype("uint32") << 16).view("float32")
        result = result.reshape(self.chunk_shape, order=self.order)
        return result[tuple(slice(0, count) for count in part.clipped_shape)] if self.shape else result

    def read(self):
        """Assemble a bounded array from its clipped chunks and confirmed fill."""
        import numpy as np

        dtype = np.dtype("f4") if self.bf16 else self.dtype
        estimate = math.prod(self.shape) * dtype.itemsize
        if estimate > chunks.MAX_CHUNK_BYTES or math.prod(self.grid) > MAX_GRID:
            raise ValueError("Zarr array exceeds the assembly budget")
        pparse.memory.admit(estimate, "Zarr array")
        result = np.empty(self.shape, dtype=dtype)
        if not result.size:
            return result
        for index in itertools.product(*(range(n) for n in self.grid)):
            part = self.load_chunk(index)
            bounds = tuple(slice(i * c, i * c + n) for i, c, n in zip(index, self.chunk_shape, part.shape))
            result[bounds] = part
        return result
