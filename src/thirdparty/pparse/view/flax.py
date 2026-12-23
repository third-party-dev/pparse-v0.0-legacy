"""Flax tensors: msgpack ndarray leaves (chunked ones joined), shard indexes and Orbax checkpoints."""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.msgpack import meta
from thirdparty.pparse.lazy.msgpack.state import _scalar
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.espresso import _plain

CHUNKED = "__msgpack_chunked_array__"
_HEAD = 4096
MAX_SHARDS = 100000


def dtype_name(numpy_name: str) -> str:
    """numpy/ml-dtypes spelling -> registry name."""
    name = numpy_name.lstrip("<|>=")
    for prefix, short in (("bfloat", "BF"), ("float8_", "F8_"), ("float", "F"), ("uint", "U"), ("int", "I"), ("complex", "C")):
        if name.startswith(prefix):
            return short + name[len(prefix) :].upper()
    return name.upper()


MAX_NESTING = 64  # arrays inside arrays of one ndarray header; deeper is refused by name


def _element(data: bytes, at: int, depth: int = 0) -> Tuple[Any, int]:
    """Decode one msgpack element of a short header (arrays of scalars, str, bin header)."""
    if depth > MAX_NESTING:
        raise pparse.UnsupportedFormatException(f"Flax ndarray header nested deeper than {MAX_NESTING}")
    try:
        head = meta.header(data, at)
    except ValueError as error:
        raise pparse.UnsupportedFormatException(str(error)) from error
    if head is None or head.kind in ("map", "ext"):
        raise pparse.UnsupportedFormatException("unexpected element in a Flax ndarray")
    start = at + head.header_len
    if head.kind == "array":
        if head.children > 64:
            raise pparse.UnsupportedFormatException("implausible Flax ndarray rank")
        items = []
        for _ in range(head.children):
            item, start = _element(data, start, depth + 1)
            items.append(item)
        return items, start
    if head.kind == "bin":
        return ("bin", start, head.body_len), start
    body = data[start : start + head.body_len]
    if len(body) != head.body_len:
        raise pparse.UnsupportedFormatException("truncated Flax ndarray header")
    if head.kind == "str":
        return body.decode("utf-8", "replace"), start + head.body_len
    return _scalar(data[at], head.kind, body), start + head.body_len


class Flax(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.flax"
    RESULT_KEY = "flax"
    DEFAULT_NAME = "flax_model.msgpack"

    def __init__(self, tolerant: bool = True) -> None:
        super().__init__(tolerant=tolerant)
        self._directory: Optional[str] = None
        self._zarr: Any = None
        self._shards: Dict[str, "Flax"] = {}

    def open_fpath(self, fpath: str, recursion: Any = None) -> Any:
        """A state file, a shard index, or an Orbax checkpoint directory."""
        if os.path.isdir(fpath):
            fpath = os.path.join(fpath, "_METADATA")
        self._directory = os.path.dirname(os.path.abspath(fpath))
        return super().open_fpath(fpath, recursion=recursion)

    def kind(self) -> str:
        """``state``, ``index`` or ``orbax``."""
        value = self.root_node().value
        if value.get("kind") != "json":
            return value.get("kind", "")
        return "orbax" if "tree_metadata" in _plain(value["json"]) else "index"

    def regions(self) -> List[Dict[str, Any]]:
        return [dict(region) for region in self.root_node().value.get("regions", [])]

    def metadata(self) -> Dict[str, Any]:
        value = self.root_node().value
        info: Dict[str, Any] = dict(kind=self.kind())
        if "json" in value:
            document = _plain(value["json"])
            keys = ("metadata", "use_ocdbt", "use_zarr3", "custom_metadata")
            info.update({key: document[key] for key in keys if key in document})
        else:
            info["values"] = dict(self._leaves()[1])
        return info

    # ---- msgpack ----

    def _document(self) -> Any:
        found = self.root_node().value.get("msgpack")
        while isinstance(found, pparse.Node) and isinstance(found.value, (pparse.Node, list)):
            items = found.value
            found = items[0] if isinstance(items, list) and items else (None if isinstance(items, list) else items)
        return found

    def _ndarray(self, ext: pparse.Node) -> Dict[str, Any]:
        """``(shape, dtype, data)`` of an ext 1/3 payload, reading only its header."""
        payload = ext.value["data"]
        offset, size = payload.tell(), payload.ctx().size
        window = SourceWindow(self._extraction)
        head = window.read(offset, min(size, _HEAD))
        fields, _ = _element(head, 0)
        if not (isinstance(fields, list) and len(fields) == 3 and isinstance(fields[2], tuple)):
            raise pparse.UnsupportedFormatException("Flax ndarray is not (shape, dtype, bytes)")
        shape, name, (_, start, length) = fields
        if not all(isinstance(dim, int) and dim >= 0 for dim in shape) or start + length != size:
            raise pparse.UnsupportedFormatException("Flax ndarray lengths disagree")
        dtype = dtype_name(str(name))
        digits = re.match(r"(?:BF|F8_|F|U|I|C)(\d+)", dtype)
        bits = 8 if dtype.startswith("F8_") or dtype == "BOOL" else int(digits.group(1)) if digits else None
        # Sub-byte types are stored one element to a byte by numpy/ml-dtypes.
        if bits is not None and math.prod(shape) * (max(bits, 8) // 8) != length:
            raise pparse.UnsupportedFormatException("Flax ndarray shape and byte count disagree")
        return dict(shape=shape, type=dtype, numpy_type=str(name), offset=offset - window.start + start, nbytes=length)

    def _leaves(self) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Any]]]:
        """``(tensors, other leaves)`` of the state dict, in file order."""
        tensors: List[Dict[str, Any]] = []
        others: List[Tuple[str, Any]] = []
        work: List[Tuple[str, Any]] = [("", self._document())]
        while work:
            path, item = work.pop(0)
            if isinstance(item, pparse.Node):
                if item.ctx().kind == "ext":
                    self._leaf(path, item, tensors, others)
                    continue
                if item.ctx().kind in ("str", "bin"):
                    others.append((path, item.value))
                    continue
                value = item.value
            else:
                value = item
            if isinstance(value, dict) and CHUNKED in value:
                tensors.append(self._chunked(path, value))
            elif isinstance(value, dict):
                prefix = path + "/" if path else ""
                work[:0] = [(f"{prefix}{key}", child) for key, child in value.items()]
            else:
                others.append((path, value))
        return tensors, others

    def _leaf(self, path: str, node: pparse.Node, tensors: list, others: list) -> None:
        kind = node.value["ext_type"]
        try:
            if kind in (1, 3):
                record = dict(name=path, errors=[], **self._ndarray(node))
                if kind == 3:
                    record["numpy_scalar"] = True
                tensors.append(record)
            elif kind == 2:
                payload = node.value["data"]
                data = SourceWindow(self._extraction).read(payload.tell(), min(payload.ctx().size, 32))
                parts, _ = _element(data, 0)
                others.append((path, complex(*parts)))
            else:
                others.append((path, f"ext type {kind}"))
        except (pparse.UnsupportedFormatException, TypeError, ValueError) as error:
            tensors.append(dict(name=path, type=None, shape=None, offset=None, nbytes=None, errors=[str(error)]))

    def _chunked(self, path: str, value: Dict[str, Any]) -> Dict[str, Any]:
        record = dict(name=path, type=None, shape=None, offset=None, nbytes=None, chunks=[], errors=[])
        try:
            shape = _plain(value["shape"])
            record["shape"] = [shape[str(i)] for i in range(len(shape))]
            chunks = value["chunks"]
            chunks = chunks.value if isinstance(chunks, pparse.Node) else chunks
            for index in range(len(chunks)):
                record["chunks"].append(self._ndarray(chunks[str(index)]))
            record["type"] = record["chunks"][0]["type"] if record["chunks"] else None
            record["nbytes"] = sum(chunk["nbytes"] for chunk in record["chunks"])
        except (pparse.UnsupportedFormatException, KeyError, TypeError) as error:
            record["errors"].append(f"bad chunked array: {error}")
        return record

    # ---- shard index and Orbax ----

    def _weight_map(self) -> Dict[str, str]:
        found = _plain(self.root_node().value["json"]).get("weight_map")
        return found if isinstance(found, dict) else {}

    def _shard(self, name: str) -> Optional["Flax"]:
        if name not in self._shards:
            if self._directory is None or os.path.basename(name) != name or len(self._shards) >= MAX_SHARDS:
                return None
            path = os.path.join(self._directory, name)
            if not os.path.isfile(path):
                return None
            self._shards[name] = Flax(tolerant=self.tolerant).open_fpath(path)
        return self._shards[name]

    def _orbax_tensors(self) -> List[Dict[str, Any]]:
        from thirdparty.pparse.view.zarr import Zarr

        tree = _plain(self.root_node().value["json"]).get("tree_metadata") or {}
        if self._zarr is None and self._directory is not None:
            try:
                self._zarr = Zarr(tolerant=self.tolerant).open_fpath(self._directory)
            except (pparse.UnsupportedFormatException, pparse.EndOfDataException, OSError) as error:
                self._record(error)
        records = []
        for entry in tree.values():
            keys = [str(part.get("key")) for part in entry.get("key_metadata", [])]
            kind = entry.get("value_metadata", {}).get("value_type")
            record = dict(name="/".join(keys), value_type=kind, type=None, shape=None, errors=[])
            array = self._zarr.arrays.get(".".join(keys)) if self._zarr is not None else None
            if array is None:
                if kind not in ("None", "Dict", "List", "Tuple"):
                    record["errors"].append("array not found in the store")
            else:
                record.update(type="BF16" if getattr(array, "bf16", False) else dtype_name(array.dtype.name))
                record.update(shape=list(array.shape), array=array)
                expected = entry.get("value_metadata", {}).get("write_shape")
                if expected is not None and list(expected) != record["shape"]:
                    record["errors"].append("shape differs from the PyTree metadata")
            records.append(record)
        return records

    def tensors(self) -> List[Dict[str, Any]]:
        kind = self.kind()
        if kind == "orbax":
            return self._orbax_tensors()
        if kind == "state":
            return self._leaves()[0]
        records = []
        loaded: Dict[str, Dict[str, Any]] = {}
        for name, shard in self._weight_map().items():
            view = self._shard(str(shard))
            if view is not None and str(shard) not in loaded:
                loaded[str(shard)] = {t["name"]: t for t in view.tensors()}
            found = loaded.get(str(shard), {}).get(name)
            if found is None:
                records.append(
                    dict(name=name, data_file=shard, type=None, shape=None, offset=None, nbytes=None,
                         errors=["shard or tensor missing"])
                )
            else:
                records.append(dict(found, data_file=shard))
        return records

    def tensor_data(self, tensor: Dict[str, Any]) -> Optional[bytes]:
        """Raw C-order bytes (chunks joined); Orbax arrays are decoded from their stored chunks."""
        if tensor.get("array") is not None:
            values = tensor["array"].read()
            if tensor["type"] == "BF16":  # read() widens to float32; the upper half is the stored value
                return (values.view("<u4") >> 16).astype("<u2").tobytes()
            return values.tobytes()
        if tensor.get("data_file") is not None:
            view = self._shard(tensor["data_file"])
            return None if view is None else view.tensor_data(dict(tensor, data_file=None))
        window = SourceWindow(self._extraction)
        parts = tensor.get("chunks") or [tensor]
        if any(part.get("offset") is None for part in parts):
            return None
        return b"".join(window.read(window.start + part["offset"], part["nbytes"]) for part in parts)
