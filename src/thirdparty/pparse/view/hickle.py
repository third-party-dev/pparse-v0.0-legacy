"""Static Hickle conventions over the HDF5 tree."""

from __future__ import annotations

import ast
import io
import math
import re

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.hdf5 import Hdf5

ARRAY_TYPES = {"ndarray", "np_matrix", "<class 'numpy.ndarray'>", "<type 'numpy.ndarray'>"}
VERSION = re.compile(r"([345])\.\d+(?:\.\d+)?(?:[a-zA-Z0-9.+-]+)?")


def _text(value):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, bytes):
        return value.decode("ascii", "replace")
    return value if isinstance(value, str) else None


def _reference(value):
    if not isinstance(value, dict) or value.get("shape") != []:
        return None
    dtype, raw = value.get("dtype", {}), value.get("raw")
    if dtype.get("reference") != "object" or not isinstance(raw, bytes) or len(raw) not in (4, 8):
        return None
    return int.from_bytes(raw, "little") or None


def _dump_metadata(hdf5, path, require_data=True):
    try:
        attrs = hdf5.attrs(path)
    except (KeyError, pparse.EndOfDataException):
        return None
    version = _text(attrs.get("HICKLE_VERSION"))
    modern = version is not None
    if not modern and _text(attrs.get("CLASS")) == "hickle":
        version = _text(attrs.get("VERSION"))
    match = VERSION.fullmatch(version or "")
    if match is None or modern != (match[1] != "3"):
        return None
    root = hdf5.get(path, follow=False)
    if root is None:
        return None
    links = root.value.get("links", {})
    names = [name for name in links if name.startswith("data_")] if not modern else ["data"]
    if require_data and not any(name in links for name in names):
        return None
    python = attrs.get("HICKLE_PYTHON_VERSION" if modern else "PYTHON_VERSION")
    return {"version": version, "python_version": _text(python), "path": path, "data": names}


def probe_hdf5_head(head):
    """Confirm root attributes within a captured HDF5 prefix."""
    head = head[:4096]
    if b"HICKLE_VERSION" not in head and (b"CLASS" not in head or b"VERSION" not in head):
        return None
    hdf5 = Hdf5(defer_bytes=0).from_bytesio(io.BytesIO(head), recursion=pparse.RecursionControl(max_depth=2))
    try:
        metadata = _dump_metadata(hdf5, "/", require_data=False)
    except (AttributeError, pparse.UnsupportedFormatException, ValueError):
        return None
    return None if metadata is None else metadata["version"]


class HickleTensor(pparse.Tensor):
    def __init__(self, view, record):
        self.view = view
        self.record = record
        self.name = record["name"]

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return list(self.record["shape"])

    def get_data_bytes(self):
        return self.view.read(self.record["path"])

    def as_numpy(self):
        return self.view.array(self.record["path"])

    def as_array(self):
        return self.as_numpy().tolist()


class Hickle(Hdf5):
    """Read native array datasets and describe references without opening pickle data."""

    DEFAULT_NAME = "unnamed.hkl"

    def __init__(self, extraction=None, tolerant=True, path="/"):
        super().__init__(extraction=extraction, tolerant=tolerant, defer_bytes=0)
        self.path = path

    def _after_load(self):
        if self.metadata() is None:
            raise pparse.UnsupportedFormatException("Missing Hickle dump attributes and data root")

    def metadata(self):
        return _dump_metadata(self, self.path)

    def tensors(self):
        return [HickleTensor(self, obj) for obj in self.objects() if obj["kind"] == "tensor"]

    def tensor(self, name):
        for tensor in self.tensors():
            if tensor.name == name:
                return tensor
        raise KeyError(name)

    def _address_paths(self, root):
        prefix = root.rstrip("/") + "/"
        return {node.ctx().address: path for path, node in self.walk() if path.startswith(prefix)}

    def _base_types(self, table):
        paths = self._address_paths(table)
        types = {}
        for address, path in paths.items():
            base = _reference(self.attrs(path).get("base_type"))
            if base in paths:
                types[address] = paths[base].rsplit("/", 1)[-1]
        return types

    def _ranges_relative(self, value):
        ranges = self._ranges(value)
        base = source_window(self._extraction)[1]
        return [] if ranges is None else [[offset - base, length] for offset, length in ranges]

    def objects(self):
        metadata = self.metadata()
        if metadata is None:
            return []
        prefix = metadata["path"].rstrip("/")
        table = f"{prefix}/hickle_types_table"
        types = self._base_types(table)
        paths = self._address_paths(self.path)
        version = int(metadata["version"].split(".", 1)[0])
        result = []
        pending = [(f"{prefix}/{name}", "", None) for name in reversed(metadata["data"])]
        seen = set()
        while pending:
            path, logical, parent_type = pending.pop()
            node = self.get(path, follow=False)
            if not isinstance(node, pparse.Node):
                continue
            address = node.ctx().address
            if address in seen:
                result.append({"path": path, "name": logical, "kind": "alias", "target": paths.get(address)})
                continue
            seen.add(address)
            value, attrs = node.value, self.attrs(path)
            component = _key_name(path.rsplit("/", 1)[-1], attrs)
            if parent_type not in (None, "dict_item"):
                logical = f"{logical}/{component}" if logical else component
            base = types.get(_reference(attrs.get("type"))) or _text(attrs.get("base_type")) or _text(attrs.get("type"))
            obj = {"path": path, "name": logical or component, "base_type": base, "kind": value.get("kind")}
            if value.get("kind") == "dataset":
                dtype = value.get("dtype") or {}
                shape = value.get("shape")
                ranges = self._ranges_relative(value)
                obj.update(shape=shape, dtype=dtype, ranges=ranges, np_dtype=_text(attrs.get("np_dtype")))
                if dtype.get("reference") == "object" and shape == [] and not attrs.get("type"):
                    try:
                        target = paths.get(int.from_bytes(self.read(path), "little"))
                    except (pparse.EndOfDataException, pparse.UnsupportedFormatException):
                        target = None
                    obj.update(kind="alias", target=target)
                elif base == "pickle" or (version >= 5 and not attrs.get("type") and base is None):
                    obj.update(kind="opaque", evidence="Hickle pickle fallback dataset")
                elif base in ARRAY_TYPES and dtype.get("name") and shape is not None:
                    elements = math.prod(shape)
                    obj.update(kind="tensor", type=dtype["name"], elem_count=elements, nbytes=elements * dtype["size"])
                elif base in ARRAY_TYPES:
                    obj.update(kind="opaque", evidence="unsupported native array datatype")
            result.append(obj)
            for name in reversed(tuple(value.get("links", {}))):
                pending.append((f"{path}/{name}", logical, base or "group"))
        return result

    def opaque_regions(self):
        metadata = self.metadata()
        if metadata is None:
            return []
        table = metadata["path"].rstrip("/") + "/hickle_types_table"
        entries = [(obj["path"], obj["evidence"], obj["ranges"]) for obj in self.objects() if obj["kind"] == "opaque"]
        for path, node in self.walk():
            if path.startswith(table + "/") and self.attrs(path).get("base_type") is not None:
                entries.append((path, "serialized Python type record", self._ranges_relative(node.value)))
        return [
            {"kind": "opaque", "name": name, "evidence": evidence, "offset": offset, "length": length}
            for name, evidence, ranges in entries
            for offset, length in ranges or [(None, None)]
        ]


def _key_name(component, attrs):
    if _text(attrs.get("key_base_type")) != "str" and _text(attrs.get("key_type")) != "<class 'str'>":
        return component
    try:
        value = ast.literal_eval(component)
    except (ValueError, SyntaxError, RecursionError):
        return component
    return value if isinstance(value, str) else component
