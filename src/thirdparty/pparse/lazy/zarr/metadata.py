"""Zarr metadata names and checked, plain JSON layout fields."""

from __future__ import annotations

from pathlib import PurePosixPath

import thirdparty.pparse.lib as pparse

NAMES = (".zarray", ".zgroup", "zarr.json")
AUXILIARY = (".zattrs", ".zmetadata")
MAX_METADATA = 1 << 20
MAX_RANK = 32
MAX_DIM = (1 << 63) - 1

V3_FIELDS = frozenset({
    "zarr_format", "node_type", "attributes", "consolidated_metadata", "shape", "data_type", "chunk_grid",
    "chunk_key_encoding", "fill_value", "codecs", "dimension_names", "storage_transformers",
})


def basename(key: str) -> str:
    return PurePosixPath(key).name


def classify(name: str, value: object) -> tuple[int, str] | None:
    if not isinstance(value, dict) or type(value.get("zarr_format")) is not int:
        return None
    version = value["zarr_format"]
    if name == ".zgroup" and version == 2:
        return version, "group"
    if name == ".zarray" and version == 2 and {"shape", "chunks", "dtype"} <= value.keys():
        if isinstance(value["shape"], list) and isinstance(value["chunks"], list):
            return version, "array"
    if name == "zarr.json" and version == 3:
        kind = value.get("node_type")
        if kind == "group":
            return version, "group"
        if kind == "array" and {"shape", "data_type", "chunk_grid", "chunk_key_encoding", "codecs"} <= value.keys():
            if isinstance(value["shape"], list) and isinstance(value["codecs"], list):
                return version, "array"
    return None


def dimensions(shape: object, *, chunks: bool = False) -> tuple[int, ...]:
    if not isinstance(shape, list) or len(shape) > MAX_RANK:
        raise ValueError("invalid Zarr shape rank")
    minimum = int(chunks)
    if any(type(n) is not int or not minimum <= n <= MAX_DIM for n in shape):
        raise ValueError("invalid Zarr dimension")
    return tuple(shape)


def declaration(value: object) -> tuple[str, dict]:
    """Interpret a v3 extension declaration while leaving the original untouched."""
    if isinstance(value, str):
        return value, {}
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError("invalid Zarr extension declaration")
    config = value.get("configuration", {})
    if not isinstance(config, dict) or type(value.get("must_understand", True)) is not bool:
        raise ValueError("invalid Zarr extension configuration")
    return value["name"], config


def required_unknown(value: dict) -> list[str]:
    return [
        name for name, declaration in value.items()
        if name not in V3_FIELDS and (
            not isinstance(declaration, dict) or declaration.get("must_understand") is not False
        )
    ]


def plain(value: object) -> object:
    """Project loaded JSON nodes to plain values without Python recursion."""
    result = [None]
    pending = [(result, 0, value)]
    while pending:
        parent, key, item = pending.pop()
        if isinstance(item, pparse.Node):
            item = item._value
        if isinstance(item, list):
            target: list = [None] * len(item)
            parent[key] = target
            pending.extend((target, i, child) for i, child in enumerate(item))
        elif isinstance(item, dict):
            mapping: dict = dict.fromkeys(item)
            parent[key] = mapping
            pending.extend((mapping, name, child) for name, child in item.items())
        else:
            parent[key] = item
    return result[0]
