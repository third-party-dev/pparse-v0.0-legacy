"""Validated Zarr chunk layout, indexed shards and bounded byte pipelines."""

from __future__ import annotations

import math
import struct
from typing import Callable

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr.metadata import declaration, dimensions
from thirdparty.pparse.lib.codecs import UnknownCodecError, codec
from thirdparty.pparse.lib.crc32c import crc32c

MAX_CHUNK_BYTES = 64 << 20
MAX_INDEX_ENTRIES = 100_000
MISSING = (1 << 64) - 1


def key_encoding(doc: dict, version: int) -> tuple[str, str]:
    if version == 2:
        name, separator = "v2", doc.get("dimension_separator", ".")
    else:
        name, cfg = declaration(doc["chunk_key_encoding"])
        separator = cfg.get("separator", "/" if name == "default" else ".")
    if name not in ("v2", "default") or separator not in (".", "/"):
        raise ValueError("unsupported Zarr chunk key encoding")
    return name, separator


def key_for(index: tuple[int, ...], name: str, separator: str) -> str:
    if name == "default":
        return separator.join(("c", *map(str, index)))
    return separator.join(map(str, index)) if index else "0"


def coordinate(key: str, shape: tuple[int, ...], name: str, separator: str) -> tuple[int, ...] | None:
    if not shape:
        return () if key == key_for((), name, separator) else None
    parts = key.split(separator)
    if name == "default":
        if parts[0] != "c":
            return None
        parts = parts[1:]
    if len(parts) != len(shape) or any(not p.isascii() or not p.isdecimal() or len(p) > 19 for p in parts):
        return None
    index = tuple(map(int, parts))
    if key != key_for(index, name, separator) or any(i >= cells for i, cells in zip(index, shape)):
        return None
    return index


def grid(shape: tuple[int, ...], sizes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((n + c - 1) // c for n, c in zip(shape, sizes))


def _endian(config: dict) -> str:
    endian = config.get("endian", "little")
    if endian not in ("little", "big"):
        raise ValueError("unsupported Zarr bytes endianness")
    return "<" if endian == "little" else ">"


def pipeline(declarations: list) -> tuple[str, list[str]]:
    types = [declaration(item) for item in declarations]
    if not types or types[0][0] != "bytes":
        raise ValueError("unsupported Zarr array-to-bytes codec")
    subsequent = [name for name, _ in types[1:]]
    if subsequent not in ([], ["zstd"], ["crc32c"], ["zstd", "crc32c"]):
        raise ValueError("unsupported Zarr bytes-to-bytes pipeline")
    return _endian(types[0][1]), subsequent


def decode(reader: pparse.Range, expected: int, codecs: list[str]) -> bytes:
    if expected > MAX_CHUNK_BYTES or reader.length() > MAX_CHUNK_BYTES:
        raise ValueError("Zarr chunk exceeds the byte limit")
    pparse.memory.admit(expected + reader.length(), "Zarr decoded chunk")
    data = bytes(reader.peek(reader.length()))
    if len(data) != reader.length():
        raise pparse.EndOfDataException("Zarr chunk is truncated")
    for name in reversed(codecs):
        if name == "crc32c":
            if len(data) < 4 or crc32c(data[:-4]) != int.from_bytes(data[-4:], "little"):
                raise pparse.UnsupportedFormatException("Zarr chunk CRC32C mismatch")
            data = data[:-4]
        else:
            try:
                decoder = codec(name).new_decoder()
            except UnknownCodecError:
                raise pparse.UnsupportedFormatException(f"Zarr chunk codec {name!r} is unavailable") from None
            data = decoder.decompress(data, expected + 1)
            if len(data) != expected or not decoder.eof or decoder.unused_data:
                raise pparse.UnsupportedFormatException("Zarr compressed chunk does not match its declared extent")
    if len(data) > expected:
        raise pparse.UnsupportedFormatException("Zarr chunk exceeds its decoded extent")
    if len(data) < expected:
        raise pparse.EndOfDataException(f"Zarr chunk has {len(data)} bytes, expected {expected}")
    return data


class Sharding:
    def __init__(self, cfg: dict, outer: tuple[int, ...]) -> None:
        self.inner = dimensions(cfg.get("chunk_shape"), chunks=True)
        if len(self.inner) != len(outer) or any(a % b for a, b in zip(outer, self.inner)):
            raise ValueError("Zarr inner chunk shape does not divide shard shape")
        self.counts = tuple(a // b for a, b in zip(outer, self.inner))
        self.count = math.prod(self.counts)
        if self.count > MAX_INDEX_ENTRIES:
            raise ValueError("Zarr shard index exceeds entry limit")
        codecs = cfg.get("index_codecs", [])
        self.endian, stages = pipeline(codecs)
        if stages != ["crc32c"]:
            raise ValueError("unsupported Zarr shard index codec pipeline")
        self.location = cfg.get("index_location", "end")
        if self.location not in ("start", "end"):
            raise ValueError("invalid Zarr shard index location")
        self.byte_order, self.codecs = pipeline(cfg.get("codecs", []))

    def index(self, reader: pparse.Range) -> tuple[tuple[int, int], list[tuple[int, int] | None]]:
        size = reader.length()
        extent = self.count * 16 + 4
        if extent > size:
            raise pparse.EndOfDataException("Zarr shard index is truncated")
        at = 0 if self.location == "start" else size - extent
        source = reader.dup()
        source.seek(reader.start() + at)
        span = pparse.Range(source, extent)
        raw = decode(span, extent - 4, ["crc32c"])
        records = []
        for offset, length in struct.iter_unpack(self.endian + "QQ", raw):
            if offset == MISSING and length == MISSING:
                records.append(None)
                continue
            if offset == MISSING or length == MISSING or offset + length > size:
                raise pparse.UnsupportedFormatException("invalid Zarr shard payload extent")
            if (self.location == "start" and offset < extent) or (self.location == "end" and offset + length > at):
                raise pparse.UnsupportedFormatException("Zarr shard payload overlaps its index")
            records.append((offset, length))
        return (at, extent), records

    def slot(self, index: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
        outer = tuple(i // n for i, n in zip(index, self.counts))
        flat = 0
        for i, count in zip(index, self.counts):
            flat = flat * count + i % count
        return outer, flat


def subrange(open_reader: Callable[[], pparse.Range], offset: int, size: int) -> pparse.Range:
    reader = open_reader()
    if offset + size > reader.length():
        raise pparse.EndOfDataException("Zarr extent exceeds its backing value")
    reader.seek(reader.start() + offset)
    return pparse.Range(reader, size)
