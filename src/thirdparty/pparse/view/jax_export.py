"""JAX Export signature and metadata with access to the embedded MLIR view."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.jax_export import MODULE
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.mlir import Mlir


class JaxExport(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "jax_export"
    DEFAULT_NAME = "unnamed.jax"

    def _table(self) -> pparse.Node:
        return self.root_node().value["flatbuffers"].value["root_table"]

    def signature(self) -> dict:
        table = self._table()
        schema = table.ctx().parser().schema
        dtype_enum = next(enum for enum in schema.enums if enum["name"].endswith(".DType"))
        dtypes = {value["value"]: value["name"] for value in dtype_enum["values"]}
        result = {}
        for direction, label in (("in", "inputs"), ("out", "outputs")):
            fields = table.value
            idxs = fields.get(f"{direction}_avals_idxs")
            if idxs is not None:
                unique_vector = fields.get("unique_avals")
                if unique_vector is None:
                    raise pparse.UnsupportedFormatException("JAX Export indexed signature has no aval table")
                unique = unique_vector.value
                avals = []
                for index in idxs.value:
                    if not 0 <= index < len(unique):
                        raise pparse.UnsupportedFormatException(f"JAX Export aval index {index} is out of range")
                    avals.append(unique[index])
            else:
                vector = fields.get(f"{direction}_avals")
                avals = [] if vector is None else vector.value
            records = []
            for index, aval in enumerate(avals):
                fields = aval.value
                dtype = fields.get("dtype", 0)
                shape = fields.get("shape")
                records.append(
                    {
                        "index": index,
                        "dtype": dtypes.get(dtype),
                        "dtype_id": dtype,
                        "shape": [] if shape is None else [dim.value for dim in shape.value],
                    }
                )
            result[label] = records
        return result

    def metadata(self) -> dict:
        fields = self._table().value
        keys = (
            "function_name",
            "jax_version",
            "serialization_version",
            "calling_convention_version",
            "uses_global_constants",
            "nr_devices",
            "nr_devices_short",
        )
        result = {key: fields[key] for key in keys if key in fields}
        platforms = fields.get("platforms")
        result["platforms"] = [] if platforms is None else [value.value for value in platforms.value]
        return result

    def module(self) -> Mlir:
        record = self.root_node().value["module"]
        child = self._extraction.children()[record["child"]]
        root = child.results().get(Mlir.RESULT_KEY)
        if root is None:
            parser = pparse.default_registry().parser(Mlir.PARSER_MODULE)()(child, Mlir.RESULT_KEY)
            root = parser.new_result_root()
        root.load()
        return Mlir(extraction=child, tolerant=self.tolerant)

    def graph(self) -> dict:
        return self.module().graph()

    def tensors(self) -> list:
        return self.module().tensors()
