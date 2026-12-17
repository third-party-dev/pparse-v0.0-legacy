"""View MLIR bytecode: file map, tables, tensors, IR graph and provenance.

Layout and evidence: ``docs/formats/FORMAT-mlir.md``. Index references in the
parse tree are resolved here through ``lazy.mlir.model.Tables`` (bounded
depth, no recursion into hostile cycles).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlir import MODULE
from thirdparty.pparse.lazy.mlir import model
from thirdparty.pparse.view.base import View


class MlirTensor(pparse.Tensor):
    """One tensor of an MLIR module: dense/array/resource attribute or external parameter."""

    def __init__(self, record: Dict[str, Any]) -> None:
        self._record = record

    @property
    def name(self) -> str:
        return self._record["name"]

    @property
    def record(self) -> Dict[str, Any]:
        return self._record

    def get_type(self) -> str:
        dtype = self._record.get("type")
        if dtype is None:
            raise ValueError(f"MLIR tensor {self.name!r}: element type {self._record.get('scalar')!r} has no registry dtype")
        return dtype

    def get_shape(self) -> List[int]:
        return list(self._record.get("shape") or [])

    def get_data_bytes(self) -> bytes:
        data = self._record.get("data")
        if not isinstance(data, pparse.Node):
            why = data.get("evidence") if isinstance(data, dict) else "no data"
            raise ValueError(f"MLIR tensor {self.name!r}: {why}")
        return bytes(data.value)

    def as_array(self) -> tuple:
        return tuple(self.as_numpy().ravel().tolist())

    def as_numpy(self) -> numpy.ndarray:
        """Decode to numpy, expanding splats and bit-packed i1 (FORMAT §Tensors)."""
        dtype = self.get_type()
        record = self._record
        if record.get("status") != "ok":
            raise ValueError(f"MLIR tensor {self.name!r}: {record.get('status')}")
        shape = self.get_shape()
        count = record["elem_count"]
        raw = self.get_data_bytes()
        if record.get("packing") == "bits_lsb":
            bits = numpy.unpackbits(numpy.frombuffer(raw, numpy.uint8), bitorder="little")
            arr = bits[: (1 if record.get("splat") else count)].astype(numpy.bool_)
        else:
            np_type = self.STTYPE_NP_MAP.get(dtype)
            if np_type is None:
                raise ValueError(f"MLIR tensor {self.name!r}: numpy conversion unavailable for {dtype}")
            arr = numpy.frombuffer(raw, dtype=numpy.dtype(np_type).newbyteorder("<"))
        if record.get("splat"):
            arr = numpy.full(count, arr[0], dtype=arr.dtype)
        return arr.reshape(shape)


class Mlir(View):
    """An MLIR bytecode module (``.mlirbc``) or an identified MLIR text file."""

    PARSER_MODULE = MODULE
    RESULT_KEY = "mlir"
    DEFAULT_NAME = "module.mlirbc"

    # ----- root and tables -----
    @property
    def value(self) -> Dict[str, Any]:
        return self.root_node().value

    @property
    def form(self) -> Optional[str]:
        return self.value.get("form")

    def tables(self) -> model.Tables:
        if self.form != "bytecode":
            raise ValueError("MLIR text form carries no tables")
        return model.Tables(self.value)

    def sections(self) -> List[Dict[str, Any]]:
        return list(self.value.get("sections", []))

    def strings(self) -> List[str]:
        return list(self.tables().strings)

    def op_names(self) -> List[str]:
        tables = self.tables()
        return [tables.op_name(i) for i in range(len(tables.op_names))]

    def attr_text(self, index: int) -> str:
        return self.tables().attr_text(index)

    def type_text(self, index: int) -> str:
        return self.tables().type_text(index)

    # ----- tensors -----
    def tensors(self) -> List[MlirTensor]:
        return [MlirTensor(t) for t in self.value.get("tensors", [])]

    def tensor_names(self) -> List[str]:
        return [t.name for t in self.tensors()]

    def tensor(self, name: str) -> MlirTensor:
        for t in self.tensors():
            if t.name == name:
                return t
        raise ValueError(f"No tensor found with name: {name}")

    def tensor_data(self, name: str) -> bytes:
        return self.tensor(name).get_data_bytes()

    # ----- graph, provenance, coverage -----
    def graph(self, load: bool = True) -> Dict[str, Any]:
        """Nodes, values, edges and functions (``model.build_graph``)."""
        tables = self.tables()
        ir = self.value.get("ir")
        if not isinstance(ir, pparse.Node):
            raise ValueError("MLIR IR section unavailable")
        return model.build_graph(tables, ir.value, load=load)

    def metadata(self) -> Dict[str, Any]:
        return dict(self.value.get("metadata") or {})

    def coverage(self) -> Dict[str, Any]:
        return dict(self.value.get("coverage") or {})

    def regions(self) -> List[Dict[str, Any]]:
        return list(self.value.get("regions", []))

    def diagnostics(self) -> List[str]:
        return list(self.value.get("diagnostics", []))
