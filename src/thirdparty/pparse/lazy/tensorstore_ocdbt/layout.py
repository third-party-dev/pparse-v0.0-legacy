"""TensorStore OCDBT v0 object header and bounded columnar records."""

from __future__ import annotations

import io
import struct

import thirdparty.pparse.lib as pparse

MAGIC = {b"\x0c\xdb\x3a\x2a": "manifest", b"\x0c\xdb\x12\x34": "version", b"\x0c\xdb\x20\xde": "btree"}
UINT64_MAX = (1 << 64) - 1
MAX_ROWS = 100_000
MAX_KEY = 65535
MAX_PREFIX_BYTES = 16 << 20
MAX_HEIGHT = 64
MAX_OBJECT = 64 << 20
HEADER_MAX = 32
CRC_SIZE = 4


class Columns:
    """A local cursor over one verified object body."""

    def __init__(self, reader: pparse.Range) -> None:
        self.reader = reader.dup()
        self.start = reader.tell()
        self.size = reader.left()

    @property
    def offset(self) -> int:
        return self.reader.tell() - self.start

    def take(self, length: int) -> bytes:
        if length > self.size - self.offset:
            raise ValueError("field extends beyond the object body")
        raw = self.reader.read(length)
        if len(raw) != length:
            raise pparse.EndOfDataException("OCDBT object body is incomplete")
        return bytes(raw)

    def skip(self, length: int) -> int:
        offset = self.offset
        if length > self.size - offset:
            raise ValueError("inline value extends beyond the object body")
        self.reader.skip(length)
        return offset

    def number(self, width: int = 1, signed: bool = False) -> int:
        return int.from_bytes(self.take(width), "little", signed=signed)

    def varint(self) -> int:
        value = 0
        for i, byte in enumerate(self.reader.peek(10)):
            if i == 9 and byte > 1:
                break
            value |= (byte & 127) << (7 * i)
            if byte < 128:
                self.reader.skip(i + 1)
                return value
        raise ValueError("invalid OCDBT varint")

    def count(self, minimum_width: int) -> int:
        count = self.varint()
        if count > min(MAX_ROWS, (self.size - self.offset) // minimum_width):
            raise ValueError("OCDBT row count exceeds body or row budget")
        return count

    def vector(self, count: int, width: int = 0) -> list[int]:
        if width:
            raw = self.take(count * width)
            if width == 1:
                return list(raw)
            return [item for item, in struct.iter_unpack("<Q", raw)]
        if count > self.size - self.offset:
            raise ValueError("OCDBT column exceeds object body")
        return [self.varint() for _ in range(count)]

    def prefixes(self, count: int) -> tuple[list[int], list[int]]:
        return ([0] + self.vector(count - 1) if count else [], self.vector(count))

    def reconstructed(self, prefixes: list[int], lengths: list[int]) -> list[bytes]:
        previous = b""
        total = 0
        values = []
        for prefix, length in zip(prefixes, lengths):
            total += prefix + length
            if prefix > len(previous) or prefix + length > MAX_KEY or total > MAX_PREFIX_BYTES:
                raise ValueError("OCDBT prefix or reconstructed byte limit exceeded")
            previous = previous[:prefix] + self.take(length)
            values.append(previous)
        return values


def header(raw: bytes) -> dict:
    kind = MAGIC.get(raw[:4])
    if kind is None:
        raise ValueError("unknown OCDBT object signature")
    if len(raw) < 14:
        raise pparse.EndOfDataException("incomplete OCDBT header")
    data = pparse.BytesIoData(io.BytesIO(raw))
    fields = Columns(pparse.Range(data.open(12), len(raw) - 12))
    try:
        version, codec = fields.varint(), fields.varint()
    except ValueError:
        if len(raw) < HEADER_MAX:
            raise pparse.EndOfDataException("incomplete OCDBT header fields") from None
        raise
    size, = struct.unpack_from("<Q", raw, 4)
    end_header = 12 + fields.offset
    if not end_header + CRC_SIZE <= size <= MAX_OBJECT:
        raise ValueError("OCDBT stored length exceeds envelope bounds")
    return dict(kind=kind, size=size, version=version, codec=codec, header_length=end_header)


def _files(body: Columns) -> list[tuple[bytes, bytes]]:
    count = body.count(2)
    prefixes, lengths = body.prefixes(count)
    bases = body.vector(count)
    paths = body.reconstructed(prefixes, lengths)
    if any(base > len(path) for path, base in zip(paths, bases)):
        raise ValueError("OCDBT path base exceeds file path")
    return [(path[:base], path[base:]) for path, base in zip(paths, bases)]


def _reference(paths: list[tuple[bytes, bytes]], file_id: int, offset: int, length: int) -> dict | None:
    if offset == UINT64_MAX and length == UINT64_MAX:
        return None
    if file_id >= len(paths) or offset + length >= UINT64_MAX:
        raise ValueError("invalid OCDBT reference")
    base, path = paths[file_id]
    return dict(base=base, path=path, offset=offset, length=length)


def _statistics(body: Columns, count: int) -> list[dict]:
    return [
        dict(keys=keys, tree_bytes=tree, indirect_bytes=values)
        for keys, tree, values in zip(body.vector(count), body.vector(count), body.vector(count))
    ]


def _versions(body: Columns, paths: list, roots: bool, height: int = 0, manifest: bool = False) -> list[dict]:
    count = body.count(16 if roots else 13)
    generations = body.vector(count)
    heights = body.vector(count, 1) if roots else []
    ids, offsets, lengths = (body.vector(count) for _ in range(3))
    stats = _statistics(body, count) if roots else body.vector(count)
    times = body.vector(count, 8)
    if not roots:
        heights = body.vector(count, 1) if manifest else [height - 1] * count
    if any(a >= b for a, b in zip(generations, generations[1:])) or any(h > MAX_HEIGHT for h in heights):
        raise ValueError("invalid OCDBT generation order or tree height")
    rows = []
    for gen, h, file_id, offset, length, item, time in zip(generations, heights, ids, offsets, lengths, stats, times):
        ref = _reference(paths, file_id, offset, length)
        if not gen or (not roots and (ref is None or item == 0 or item > gen)):
            raise ValueError("invalid OCDBT version reference")
        row = dict(generation=gen, height=h, reference=ref, commit_time=time)
        row["statistics" if roots else "generation_count"] = item
        rows.append(row)
    return rows


def _manifest(body: Columns) -> dict:
    config = dict(uuid=body.take(16).hex(), kind=body.varint(),
                  max_inline_value_bytes=body.varint(), max_decoded_node_bytes=body.varint(),
                  version_tree_arity_log2=body.number(), compression=body.varint())
    if config["compression"] == 1:
        config["zstd_level"] = body.number(4, signed=True)
    if config["compression"] not in (0, 1) or config["kind"] not in (0, 1):
        return dict(config=config, unsupported="unknown manifest configuration variant")
    if not 1 <= config["version_tree_arity_log2"] <= 16:
        raise ValueError("invalid OCDBT version arity")
    if config["kind"] == 1:
        return dict(config=config, versions=[], history=[])
    paths = _files(body)
    return dict(config=config, files=paths, versions=_versions(body, paths, True), history=_versions(body, paths, False, manifest=True))


def _btree(body: Columns) -> dict:
    height = body.number()
    if height > MAX_HEIGHT:
        raise ValueError("OCDBT B+tree height exceeds limit")
    paths = _files(body)
    count = body.count(2)
    if count == 0:
        raise ValueError("empty OCDBT B+tree node")
    prefixes, lengths = body.prefixes(count)
    common = body.vector(count) if height else []
    keys = body.reconstructed(prefixes, lengths)
    if any(a >= b for a, b in zip(keys, keys[1:])):
        raise ValueError("OCDBT B+tree keys are out of order")
    entries = []
    if height:
        ids, offsets, lengths = (body.vector(count) for _ in range(3))
        stats = _statistics(body, count)
        for key, prefix, file_id, offset, length, item in zip(keys, common, ids, offsets, lengths, stats):
            ref = _reference(paths, file_id, offset, length)
            if prefix > len(key) or ref is None:
                raise ValueError("invalid OCDBT B+tree child")
            entries.append(dict(key=key, common=key[:prefix], reference=ref, statistics=item))
    else:
        lengths, kinds = body.vector(count), body.vector(count)
        if any(kind not in (0, 1) for kind in kinds):
            raise ValueError("unknown OCDBT value kind")
        refs = sum(kinds)
        addresses = iter(zip(body.vector(refs), body.vector(refs)))
        for key, start, kind in zip(keys, lengths, kinds):
            if kind:
                file_id, offset = next(addresses)
                ref = _reference(paths, file_id, offset, start)
                if ref is None:
                    raise ValueError("invalid OCDBT indirect value")
                entries.append(dict(key=key, reference=ref))
            else:
                entries.append(dict(key=key, inline_offset=body.skip(start), length=start))
    return dict(height=height, files=paths, entries=entries)


def parse(reader: pparse.Range, kind: str) -> dict:
    body = Columns(reader)
    if kind == "manifest":
        value = _manifest(body)
    elif kind == "version":
        arity, height = body.number(), body.number()
        if not 1 <= arity <= 16 or height > MAX_HEIGHT:
            raise ValueError("invalid OCDBT version tree arity or height")
        paths = _files(body)
        entries = _versions(body, paths, height == 0, height=height)
        if not entries or len(entries) > 1 << arity:
            raise ValueError("OCDBT version node exceeds arity or has no entries")
        value = dict(arity=arity, height=height, files=paths, entries=entries)
    else:
        value = _btree(body)
    if body.offset != body.size:
        if not value.get("unsupported"):
            raise ValueError("trailing bytes in OCDBT object body")
        value["unexplained_offset"] = body.offset
    return value
