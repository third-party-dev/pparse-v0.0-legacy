#!/usr/bin/env python3

# view/gguf.py

"""GGUF view: metadata, tensors, regions and coverage over the ``lazy/gguf`` parse (docs/formats/FORMAT-gguf.md)."""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf import meta, shard_sets
from thirdparty.pparse.lib.derive import SourceWindow, source_window
from thirdparty.pparse.view.base import View

KNOWN_KINDS = ("header", "metadata", "tensor_infos", "tensor")


class GgufTensor(pparse.Tensor):
    """One tensor of a GGUF file. Plain types convert to numpy; quantized types give raw bytes and ``block``."""

    def __init__(self, gguf: Gguf, info: Dict[str, Any]) -> None:
        self._gguf = gguf
        self._info = info
        self.name: str = info["name"]
        self.nbytes: Optional[int] = info["nbytes"]
        self.errors: List[str] = list(info["errors"])

    def ggml_type(self) -> int:
        return self._info["ggml_type"]

    def ggml_type_name(self) -> str:
        return self._info["type"]

    def block(self) -> Optional[List[int]]:
        """``[elements, bytes]`` of one block, or ``None`` for an unknown type."""
        return self._info["block"]

    def is_quantized(self) -> bool:
        return self._info["type"] not in meta.PLAIN_NAMES

    def get_type(self) -> str:
        return self._info["type"]

    def get_shape(self) -> List[int]:
        return list(self._info["shape"])

    def get_offsets(self) -> Optional[List[int]]:
        """``[start, end)`` relative to the GGUF start, or ``None`` when the size is unknown."""
        if self.nbytes is None:
            return None
        start = self._info["abs_offset"]
        return [start, start + self.nbytes]

    def get_data_bytes(self) -> bytes:
        node = self._info["data"]
        if node is None:
            raise ValueError(f"gguf: no data node for tensor '{self.name}' ({'; '.join(self.errors)})")
        return node.value

    def as_array(self) -> Any:
        return self.as_numpy()

    def as_numpy(self) -> numpy.ndarray:
        name = self._info["type"]
        data = self.get_data_bytes()
        order = self._gguf.endian()
        if name in meta.PLAIN_NUMPY:
            arr = numpy.frombuffer(data, dtype=numpy.dtype(order + meta.PLAIN_NUMPY[name]))
        elif name == "BF16":
            u16 = numpy.frombuffer(data, dtype=numpy.dtype(order + "u2"))
            arr = (u16.astype(numpy.uint32) << 16).view(numpy.float32)
        else:
            raise NotImplementedError(f"gguf: as_numpy is not supported for {name}; use get_data_bytes() and block()")
        return arr.reshape(self.get_shape())


class Gguf(View):
    """GGUF model files."""

    PARSER_MODULE = "thirdparty.pparse.lazy.gguf"
    RESULT_KEY = "gguf"
    DEFAULT_NAME = "unnamed.gguf"

    # --- accessors ---
    def _value(self) -> Dict[str, Any]:
        return self.root_node().value

    def version(self) -> int:
        return self._value()["version"]

    def endian(self) -> str:
        return self._value()["endian"]

    def metadata(self) -> Dict[str, Any]:
        """The KVs as parsed: plain values, and ``Node`` for arrays that are not small scalar arrays."""
        return self._value()["metadata"]

    def kv(self, key: str) -> Any:
        """One KV with arrays resolved to lists (nested arrays too, without recursion)."""
        return self._resolve(self.metadata()[key])

    def tensor_names(self) -> List[str]:
        return [t["name"] for t in self._value()["tensors"]]

    def tensors(self) -> List[GgufTensor]:
        return [GgufTensor(self, t) for t in self._value()["tensors"]]

    def tensor(self, name: str) -> GgufTensor:
        """The first tensor named ``name`` (duplicate names are flagged in ``errors``)."""
        for info in self._value()["tensors"]:
            if info["name"] == name:
                return GgufTensor(self, info)
        raise ValueError(f"No tensor found with name: {name}")

    def split(self) -> Optional[Dict[str, Any]]:
        return self._value().get("split")

    # --- split models ---
    def shards(self) -> Dict[int, Gguf]:
        """Every shard present, by number: the members of a scanner group, or the files beside this one."""
        split = self.split() or {}
        own = (split.get("no") or 0) + 1
        found = {own: self}
        nodes = self._value().get("shards")
        if nodes is not None:
            for no, node in nodes.items():
                found[no] = type(self)(extraction=node.ctx().parser().source())
            return dict(sorted(found.items()))
        path = str(self._extraction.name()) if self._extraction is not None else ""
        folder, name = os.path.split(path)
        if split.get("count") and os.path.isfile(path):
            sets = shard_sets(os.listdir(folder or "."))
            for names in sets.values():
                if name in names.values():
                    for no, other in names.items():
                        if other != name:
                            found[no] = type(self)().open_fpath(os.path.join(folder, other))
        return dict(sorted(found.items()))

    def split_status(self) -> Optional[Dict[str, Any]]:
        """Which shards are there and whether their tensors add up; ``None`` for a model in one file."""
        split = self.split()
        if split is None:
            return None
        shards = self.shards()
        count = split.get("count") or 0
        total = sum(len(shard._value().get("tensors", [])) for shard in shards.values())
        errors = []
        for no, shard in shards.items():
            stated = shard._value().get("split") or {}
            if stated.get("no") != no - 1 or stated.get("count") != count:
                errors.append(f"shard {no} says it is {stated.get('no')} of {stated.get('count')} (counted from 0)")
        missing = [no for no in range(1, min(count, 99999) + 1) if no not in shards]
        if not missing and total != split.get("tensors_count"):
            errors.append(f"{total} tensors in all shards, {split.get('tensors_count')} expected")
        return dict(
            count=count, present=list(shards), missing=missing, tensor_count=total,
            expected_tensors=split.get("tensors_count"), errors=errors,
        )

    # --- arrays ---
    def _resolve(self, value: Any) -> Any:
        if not isinstance(value, pparse.Node):
            return value
        out: List[Any] = []
        work = [(value, out)]
        while work:
            node, target = work.pop()
            arr = node.value
            if arr["items"] is None:
                target.extend(self._scalars(arr))
                continue
            for item in arr["items"]:
                if isinstance(item, pparse.Node):
                    inner: List[Any] = []
                    target.append(inner)
                    work.append((item, inner))
                else:
                    target.append(item)
        return out

    def _scalars(self, arr: Dict[str, Any]) -> List[Any]:
        code = meta.SCALAR_CODES[arr["elem_type"]][0]
        raw = arr["data"].value
        return list(struct.unpack(f"{self.endian()}{arr['count']}{code}", raw))

    # --- regions and coverage ---
    def size(self) -> Optional[int]:
        return source_window(self._extraction)[2]

    def regions(self) -> List[Dict[str, Any]]:
        """Parser regions plus the size-dependent tail: ``length: None`` resolves to the end, then ``trailing``."""
        value = self._value()
        size = self.size()
        out = []
        for region in value["regions"]:
            region = dict(region)
            if region["length"] is None:
                region["length"] = None if size is None else max(0, size - region["offset"])
            out.append(region)
        if value["data_end"] is not None and size is not None:
            tail = size - value["data_end"]
            if tail > 0:
                zero = value["tensor_count"] == 0 and tail < value["alignment"]
                out.append(
                    dict(
                        kind="padding" if zero else "opaque", name="alignment padding" if zero else "trailing",
                        offset=value["data_end"], length=tail,
                        evidence="no tensors: gguf-py pads to the alignment" if zero else "bytes after the tiled data",
                        **(dict(fill=0, alignment=value["alignment"], verified=False) if zero else {}),
                    )
                )  # fmt: skip
        return out

    def coverage(self) -> Dict[str, Optional[int]]:
        """Bytes by class over the regions: ``known`` (structure and tensors), ``padding``, ``opaque``, plus ``size``."""
        size = self.size()
        known = padding = opaque = 0
        for region in self.regions():
            length = region["length"] or 0
            if region["kind"] in KNOWN_KINDS:
                known += length
            elif region["kind"] == "padding":
                padding += length
            else:
                opaque += length
        return dict(known=known, padding=padding, opaque=opaque, size=size)

    def verify_padding(self) -> List[Dict[str, Any]]:
        """``regions()`` with every padding region's ``verified`` set by reading its bytes (all fill)."""
        window = SourceWindow(self._extraction)
        out = self.regions()
        for region in out:
            if region["kind"] != "padding" or not region["length"]:
                continue
            raw = window.read(window.start + region["offset"], region["length"])
            region["verified"] = len(raw) == region["length"] and raw.count(region["fill"]) == len(raw)
        return out
