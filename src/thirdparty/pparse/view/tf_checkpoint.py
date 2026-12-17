"""TensorFlow V1/V2 specialization over the generic sorted-string table view."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tf_table import layout, slice_key
from thirdparty.pparse.lib.container import GroupExtraction
from thirdparty.pparse.lib.crc32c import crc32c, mask_crc32c
from thirdparty.pparse.lib.derive import source_window

DTYPES = {1: ("f4", "float_val"), 2: ("f8", "double_val"), 3: ("i4", "int_val"),
          4: ("u1", "int_val"), 5: ("i2", "int_val"), 6: ("i1", "int_val"),
          7: ("O", "string_val"), 9: ("i8", "int64_val"), 10: ("?", "bool_val"),
          17: ("u2", "int_val"), 19: ("f2", "half_val"), 22: ("u4", "uint32_val"), 23: ("u8", "uint64_val")}
ERRORS = (ValueError, KeyError, pparse.UnsupportedFormatException, pparse.EndOfDataException)
MAX_METADATA = 1 << 20
MAX_TENSOR = 64 << 20


def _value(obj):
    return obj.value if isinstance(obj, pparse.Node) else obj


@lru_cache(maxsize=3)
def _parser(name: str) -> type[pparse.Parser]:
    factory = pparse.default_registry().parser("thirdparty.pparse.lazy.protobuf")
    return factory(
        pkg_namespace="thirdparty.pparse.data", relative_path="proto/tf_checkpoint.pb",
        init_msgtype=f".tensorflow.{name}", strict_bounds=True, defer_bytes=MAX_METADATA,
    )


def _message(reader: pparse.Range, message: str) -> dict:
    if reader.length() > MAX_METADATA:
        raise ValueError("checkpoint metadata exceeds byte limit")
    root = _parser(message).from_reader(reader).new_result_root()
    root.load()
    return root.value


def _shape(node: pparse.Node | None) -> tuple[int, ...]:
    shape = _value(node) or {}
    dims = tuple(_value(dim).get("size", 0) for dim in shape.get("dim", ()))
    if shape.get("unknown_rank") or len(dims) > 32 or any(dim > (1 << 63) - 1 for dim in dims):
        raise ValueError("unsupported checkpoint tensor shape")
    return dims


def _slice(node: pparse.Node) -> list[tuple[int, int | None]]:
    result = []
    for item in node.value.get("extent", ()):
        dim = item.value
        length = dim.get("length")
        result.append((0, None) if length in (None, (1 << 64) - 1) else (dim.get("start", 0), length))
    return result


def _bounds(shape: tuple[int, ...], extents: list[tuple[int, int | None]]) -> tuple:
    if len(shape) != len(extents):
        raise ValueError("checkpoint slice rank mismatch")
    ranges = []
    for size, (start, length) in zip(shape, extents):
        length = size if length is None else length
        if start > size or length > size - start:
            raise ValueError("checkpoint slice exceeds tensor shape")
        ranges.append(slice(start, start + length))
    return tuple(ranges)


class Checkpoint:
    """Typed metadata and on-demand tensor values for one verified checkpoint."""

    def __init__(self, extraction: pparse.Extraction) -> None:
        self.extraction = extraction
        self.version = None
        self.provenance: dict = {}
        self.tensors: dict[bytes, dict] = {}

    @classmethod
    def from_table(cls, view) -> Checkpoint:
        entries = view.entries()
        first = next(entries, None)
        checkpoint = cls(view._extraction)
        if first is None or first[0] != b"":
            return checkpoint
        rows = list(entries)
        for parse in (checkpoint._v2, checkpoint._v1):
            try:
                parse(first[1], rows)
            except ERRORS:
                checkpoint.tensors.clear()
            else:
                break
        return checkpoint

    def _v2(self, header: pparse.Range, rows: list) -> None:
        meta = _message(header, "BundleHeaderProto")
        count = meta.get("num_shards", 0)
        order = meta.get("endianness", 0)
        version = _value(meta.get("version")) or {}
        if not 0 < count <= 99999 or order not in (0, 1) or version.get("producer", 0) < 1 or not rows:
            raise ValueError("no coherent TensorBundle header")
        pieces = {}
        for key, reader in rows:
            data = _message(reader, "BundleEntryProto")
            shape = _shape(data.get("shape"))
            dtype = data.get("dtype", 0)
            if not key or not 0 < dtype < 256 or "shape" not in data or key in pieces:
                raise ValueError("invalid TensorBundle entry metadata")
            extents = [_slice(extent) for extent in data.get("slices", ())]
            pieces[key] = dict(dtype=dtype, shape=shape, slices=extents)
            if extents:
                if data.get("offset", 0) or data.get("size", 0):
                    raise ValueError("sliced parent declares an unexpected data range")
                continue
            shard = data.get("shard_id", 0)
            offset, size = data.get("offset", 0), data.get("size", 0)
            if shard >= count or offset + size > (1 << 63) - 1:
                raise ValueError("invalid TensorBundle shard extent")
            descriptor = DTYPES.get(dtype)
            if descriptor is not None and descriptor[0] != "O":
                width = 1 if descriptor[0] == "?" else int(descriptor[0][1:])
                if math.prod(shape) * width != size:
                    raise ValueError("TensorBundle size disagrees with dtype and shape")
            pieces[key].update(shard=shard, offset=offset, size=size, crc32c=data.get("crc32c", 0))
        slices_by_name: dict = {}
        for key, piece in pieces.items():
            if key.startswith(b"\0"):
                name, extents = slice_key.decode(key)
                index = tuple(extents)
                slices = slices_by_name.setdefault(name, {})
                if index in slices or "shard" not in piece:
                    raise ValueError("duplicate or unresolved TensorBundle slice")
                slices[index] = piece
        for key, piece in pieces.items():
            if key.startswith(b"\0"):
                continue
            indexed = slices_by_name.pop(key, {})
            resolved = []
            for extents in piece["slices"]:
                bounds = _bounds(piece["shape"], extents)
                child = indexed.pop(tuple(extents))
                if child["shape"] != tuple(b.stop - b.start for b in bounds) or piece["dtype"] != child["dtype"]:
                    raise ValueError("TensorBundle slice shape or dtype mismatch")
                resolved.append((bounds, child))
            if indexed:
                raise ValueError("unreferenced TensorBundle slices")
            self.tensors[key] = dict(piece, parts=resolved)
        if slices_by_name:
            raise ValueError("TensorBundle slices have no logical tensor")
        if not self.tensors:
            raise ValueError("no TensorBundle tensors")
        self.version = 2
        self.provenance = dict(shards=count, byte_order="little" if order == 0 else "big", version=version)

    def _v1(self, header: pparse.Range, rows: list) -> None:
        marker = _message(header, "SavedTensorSlices")
        meta = _value(marker["meta"])
        version = _value(meta.get("versions")) or {}
        if not meta.get("tensor") or version.get("producer", 0) < 1 or "data" in marker:
            raise ValueError("no coherent V1 checkpoint metadata")
        indexed = {}
        for key, reader in rows:
            name, extents = slice_key.decode(key)
            identity = name, tuple(extents)
            if identity in indexed:
                raise ValueError("duplicate V1 checkpoint slice")
            indexed[identity] = reader
        for item in meta["tensor"]:
            row = item.value
            name = row["name"].encode()
            dims = _shape(row.get("shape"))
            dtype = row.get("type", 0)
            if not name or not 0 < dtype < 256 or name in self.tensors:
                raise ValueError("invalid V1 checkpoint tensor metadata")
            parts = []
            for scope in row.get("slice", ()):
                extents = _slice(scope)
                parts.append((_bounds(dims, extents), (indexed.pop((name, tuple(extents))), extents)))
            if not parts:
                raise ValueError("no V1 checkpoint tensor slices")
            self.tensors[name] = dict(dtype=dtype, shape=dims, parts=parts)
        if indexed:
            raise ValueError("unreferenced V1 checkpoint slices")
        self.version = 1
        self.provenance = dict(version=version)

    def shard_name(self, ordinal: int) -> str:
        source = self.extraction.anchor() if isinstance(self.extraction, GroupExtraction) else self.extraction
        prefix = Path(source.name()).name.removesuffix(".index")
        return f'{prefix}.data-{ordinal:05d}-of-{self.provenance["shards"]:05d}'

    def shard_range(self, part: dict) -> pparse.Range | dict:
        shard_name = self.shard_name(part["shard"])
        offset, length = part["offset"], part["size"]
        source = self.extraction
        shard = None
        if isinstance(source, GroupExtraction):
            shard = source.members().get(shard_name)
        elif hasattr(source.data(), "path") and isinstance(source.provenance(), pparse.Root):
            directory = Path(source.data().path()).parent
            path = directory / shard_name
            if path.is_file() and not path.is_symlink():
                shard_data = pparse.LazyFileData(str(path))
                shard = pparse.BytesExtraction(name=shard_name, reader=pparse.Range.open_ended(shard_data.open()))
        if shard is not None:
            data, base, size = source_window(shard)
            if size is not None and offset + length <= size:
                return pparse.Range(data.open(base + offset), length)
        return dict(kind="missing", name=shard_name, offset=offset, length=length,
                    evidence="shard unavailable or shorter than the declared tensor extent")

    def tensor(self, name: str | bytes):
        """Read a logical tensor, validating slice coverage and shard checksums."""
        import numpy as np

        key = name.encode() if isinstance(name, str) else name
        row = self.tensors[key]
        code, _ = DTYPES[row["dtype"]]
        dtype = np.dtype(code)
        size = math.prod(row["shape"]) * dtype.itemsize
        if size > MAX_TENSOR:
            raise ValueError("checkpoint tensor exceeds decoded byte limit")
        pparse.memory.admit(size * 3, "checkpoint tensor")
        if not row["parts"]:
            return self._v2_part(row)
        result = np.empty(row["shape"], dtype=dtype)
        coverage = np.zeros(row["shape"], dtype=np.bool_)
        for bounds, part in row["parts"]:
            if coverage[bounds].any():
                raise ValueError("checkpoint slices overlap")
            if self.version == 1:
                reader, expected = part
                data = _value(_message(reader, "SavedTensorSlices")["data"])
                if data["name"].encode() != key or _slice(data["slice"]) != expected:
                    raise ValueError("V1 checkpoint payload does not match slice key")
                values = self._v1_values(data["data"].value, row["dtype"])
                values = values.reshape(coverage[bounds].shape)
            else:
                values = self._v2_part(part)
            result[bounds] = values
            coverage[bounds] = True
        if not coverage.all():
            raise ValueError("checkpoint slices leave missing tensor values")
        return result

    @staticmethod
    def _v1_values(data: dict, kind: int):
        import numpy as np

        code, field = DTYPES[kind]
        values = []
        for item in data.get(field, ()):
            value = _value(item)
            if isinstance(value, list):
                values.extend(value)
            else:
                values.append(value)
        if kind in (3, 5, 6, 9):
            bits = 64 if kind == 9 else 32
            values = [((value + (1 << (bits - 1))) % (1 << bits)) - (1 << (bits - 1)) for value in values]
        if kind == 19:
            return np.asarray(values, dtype="u2").view("f2")
        return np.asarray(values, dtype=code)

    def _v2_part(self, part: dict):
        import numpy as np

        code, _ = DTYPES[part["dtype"]]
        reader = self.shard_range(part)
        if isinstance(reader, dict):
            raise pparse.EndOfDataException(reader["evidence"])
        if reader.length() > MAX_TENSOR:
            raise ValueError("checkpoint slice exceeds byte limit")
        data = bytes(reader.read(reader.length()))
        if len(data) != reader.length():
            raise pparse.EndOfDataException("checkpoint shard is truncated")
        order = self.provenance["byte_order"]
        if code == "O":
            return self._strings(data, part, order)
        if mask_crc32c(crc32c(data)) != part["crc32c"]:
            raise pparse.UnsupportedFormatException("checkpoint shard CRC32C mismatch")
        dtype = np.dtype(code).newbyteorder("<" if order == "little" else ">")
        return np.frombuffer(data, dtype=dtype).reshape(part["shape"])

    @staticmethod
    def _strings(data: bytes, part: dict, order: str):
        import numpy as np

        pos = 0
        crc = 0
        lengths = []
        count = math.prod(part["shape"])
        if count > len(data):
            raise ValueError("checkpoint string count exceeds shard extent")
        for _ in range(count):
            (size,), used = layout.varints(data[pos:pos + 5], 1, 32)
            pos += used
            lengths.append(size)
            crc = crc32c(size.to_bytes(4, order), crc)
        check = data[pos:pos + 4]
        if len(check) != 4 or mask_crc32c(crc) != int.from_bytes(check, order):
            raise pparse.UnsupportedFormatException("checkpoint string length CRC32C mismatch")
        payload = data[pos + 4:]
        if sum(lengths) != len(payload) or mask_crc32c(crc32c(payload, crc32c(check, crc))) != part["crc32c"]:
            raise pparse.UnsupportedFormatException("checkpoint string tensor extent or CRC32C mismatch")
        strings = []
        start = 0
        for size in lengths:
            strings.append(payload[start:start + size])
            start += size
        return np.asarray(strings, dtype=object).reshape(part["shape"])
