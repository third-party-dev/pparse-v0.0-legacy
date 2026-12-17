"""Inspect NPY arrays and NPZ members without invoking NumPy's file loaders."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Tensor(pparse.Tensor):
    def __init__(self, record, name=None):
        self.record = record
        self.name = name

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return list(self.record["shape"])

    def get_data_bytes(self):
        if "data" not in self.record:
            raise ValueError("NPY array has no bounded raw tensor data")
        return bytes(self.record["data"].value)

    def as_array(self):
        return self.as_numpy().tolist()

    def as_numpy(self):
        import numpy as np

        raw = self.get_data_bytes()
        dtype = np.lib.format.descr_to_dtype(self.record["descr"])
        if dtype.hasobject or dtype.itemsize != self.record["itemsize"]:
            raise ValueError("NPY dtype cannot be represented as the declared raw bytes on this host")
        shape = self.record["shape"]
        order = "F" if self.record["fortran_order"] else "C"
        if not raw:
            return np.empty(shape, dtype=dtype, order=order)
        return np.frombuffer(raw, dtype=dtype).reshape(shape, order=order)


class Numpy(View):
    """NPY metadata, lazy tensors, and static object-pickle inspection."""

    PARSER_MODULE = "thirdparty.pparse.lazy.numpy"
    RESULT_KEY = "numpy"
    DEFAULT_NAME = "unnamed.npy"

    def _members(self):
        archive = self.root_node().value.get("zip")
        if archive is None:
            return {}
        return {
            entry.value["fname"][:-4]: entry.value["data_child"]
            for entry in archive.value
            if entry.is_complete() and entry.value["fname"].endswith(".npy")
        }

    def array_names(self):
        """Archive keys. A standalone array has no stored name."""
        return list(self._members())

    def array(self, name=None):
        """Open a named NPZ member on demand, or return this standalone NPY view."""
        if name is None and self.root_node().value.get("format") == "npy":
            return self
        index = self._members()[name]
        child = self._extraction.children()[index]
        member = Numpy(extraction=child, tolerant=self.tolerant)
        factory = pparse.default_registry().parser(self.PARSER_MODULE)
        try:
            root = child.results().get(self.RESULT_KEY)
            if root is None:
                root = factory()(child, self.RESULT_KEY).new_result_root()
            root.load()
            if root.value.get("format") != "npy":
                raise pparse.UnsupportedFormatException("NPZ member is not an NPY array")
        except pparse.EndOfDataException as exc:
            member._record(exc)
        except pparse.UnsupportedFormatException as exc:
            if not self.tolerant:
                raise
            member._record(exc)
        return member

    def tensor(self, name=None):
        """Read the header and return a tensor whose raw bytes load on demand."""
        record = self.array(name).root_node().value["tensor"]
        return Tensor(record, name)

    def coverage(self):
        return self.root_node().value.get("coverage", {})

    def object_pickle(self, name=None):
        """Return the static pickle parse tree for an object array."""
        view = self.array(name)
        index = view.root_node().value["pickle_child"]
        child = view._extraction.children()[index]
        root = child.results().get("npy-objects")
        if root is None:
            factory = pparse.default_registry().parser("thirdparty.pparse.lazy.pickle")
            root = factory(joblib=False, single_stream=True)(child, "npy-objects").new_result_root()
        root.load()
        return root
