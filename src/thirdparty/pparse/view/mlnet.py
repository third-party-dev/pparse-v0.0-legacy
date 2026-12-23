"""Inspect ML.NET pipeline columns, provenance, and lazy parameter arrays."""

from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mlnet.meta import MODULE
from thirdparty.pparse.view.base import View

DTYPES = {"F32": "<f4", "F64": "<f8", "I32": "<i4", "U32": "<u4"}


class Tensor(pparse.Tensor):
    def __init__(self, record):
        self.record = record

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return self.record["shape"]

    def get_data_bytes(self):
        return bytes(self.record["data"].value)

    def as_numpy(self):
        import numpy as np

        record = self.record
        shape = self.get_shape()
        dtype = DTYPES[self.get_type()]
        values = np.frombuffer(self.get_data_bytes(), dtype=dtype)
        layout = record.get("layout", "dense")
        if layout == "dense":
            return values.reshape(shape)
        indices = Tensor(record["indices"]).as_numpy()
        if np.any(indices < 0) or np.any(indices >= shape[-1]):
            raise ValueError("ML.NET sparse weight index outside its shape")
        if layout == "csr":
            rows = Tensor(record["row_starts"]).as_numpy()
            if rows[0] != 0 or rows[-1] != len(indices) or np.any(rows[1:] < rows[:-1]):
                raise ValueError("invalid ML.NET sparse weight row boundaries")
            for start, end in zip(rows[:-1], rows[1:]):
                row = indices[start:end]
                if np.any(row[1:] <= row[:-1]):
                    raise ValueError("ML.NET sparse weight indices are unordered")
        elif np.any(indices[1:] <= indices[:-1]):
            raise ValueError("ML.NET sparse weight indices are unordered")
        pparse.memory.admit(prod(shape) * values.dtype.itemsize, "dense ML.NET weight view")
        dense = np.zeros(shape, dtype=dtype)
        if layout == "csr":
            for i, (start, end) in enumerate(zip(rows[:-1], rows[1:])):
                dense[i, indices[start:end]] = values[start:end]
        else:
            dense[indices] = values
        return dense

    def as_array(self):
        return self.as_numpy().tolist()


class Mlnet(View):
    """Versioned model streams and an ordered ML.NET pipeline view."""

    PARSER_MODULE = MODULE
    RESULT_KEY = "mlnet"
    DEFAULT_NAME = "model.mlnet"

    def streams(self):
        root = self.root_node()
        if root.value.get("format") == "archive":
            return {entry["path"]: entry["root"] for entry in root.value["members"] if "root" in entry}
        return {self._extraction.name(): root}

    def metadata(self):
        return self.root_node().value.get("metadata", {})

    def schemas(self):
        return {
            path: child.value["columns"] for path, child in self.streams().items() if child.value.get("format") == "idv"
        }

    def idv_values(self, path, column, limit=1 << 28):
        """Decode one IDV column of stream ``path`` (``schemas()`` keys) from its blocks: one value per row.

        Blocks are read and inflated only here; ``limit`` caps one block's uncompressed bytes."""
        from thirdparty.pparse.lazy.mlnet.idv_codecs import decode, inflate
        from thirdparty.pparse.lib.derive import source_window

        node = self.streams()[path]
        value = node.value
        if value.get("format") != "idv":
            raise ValueError(f"{path} is not an IDV stream")
        entry = next((item for item in value["columns"] if item["name"] == column), None)
        if entry is None:
            raise KeyError(column)
        data, base, _ = source_window(node.ctx().parser().source())
        rows, per_block = value["header"]["rows"], entry["rows_per_block"]
        out = []
        for index, (offset, length, uncompressed) in enumerate(entry["blocks"]):
            raw = bytes(data.open(base + offset).peek(length))
            if len(raw) != length:
                raise pparse.EndOfDataException("short IDV block", offset=base + offset, needed=length, available=len(raw))
            block = inflate(raw, entry["compression"], uncompressed, limit)
            items = min(per_block, rows - index * per_block)
            values, used = decode(entry, block, items)
            if used != len(block):
                raise pparse.UnsupportedFormatException(f"{len(block) - used} bytes left in IDV block {index} of {column}")
            out.extend(values)
        return out

    def tensors(self):
        tensors = {}
        for path, child in self.streams().items():
            body = child.value.get("body")
            if body is not None:
                for item in body.value["tensors"]:
                    tensors[f"{path}:{item['name']}"] = Tensor(item)
        return tensors

    def tensor(self, name):
        return self.tensors()[name]

    def graph(self):
        """Return nested chain membership and edges between serialized columns."""
        streams = self.streams()
        parts = {path: entry.value for path, entry in streams.items() if entry.value.get("format") == "model"}
        schema = self.schemas().get("Schema", [])
        inputs = [column["name"] for column in schema]
        pipeline = []
        ops = []
        edges = []
        issues = []
        producers = {}
        columns = [
            {"index": i, "name": column["name"], "type": column["type"], "shape": column["shape"]}
            for i, column in enumerate(schema)
        ]
        latest = {column["name"]: column["index"] for column in columns}
        consumed_versions = set()
        outputs = {}
        roots = [
            name
            for name in ("TransformerChain/Model.key", "DataLoaderModel/Model.key", "Predictor/Model.key")
            if name in parts
        ]
        if not roots and len(parts) == 1:
            roots = list(parts)

        work = [(path, pipeline, None) for path in reversed(roots)]
        while work:
            path, destination, scope = work.pop()
            part = parts.get(path)
            if part is None:
                issues.append(f"missing pipeline component {path!r}")
                continue
            header = part["header"]
            body = part.get("body")
            value = body.value if body is not None else {}
            directory = path.rsplit("/", 1)[0] if "/" in path else ""
            prefix = directory + "/" if directory else ""
            item = {"name": path, "op_type": header["loader"], "scope": scope}
            destination.append(item)
            if header["loader"] == "TransformerChain":
                item["children"] = []
                for i, inner_scope in reversed(list(enumerate(value.get("scopes", [])))):
                    work.append((f"{prefix}Transform_{i:03d}/Model.key", item["children"], inner_scope))
                continue
            index = len(ops)
            item["index"] = index
            model_path = f"{prefix}Model/Model.key"
            op = {
                **item,
                "inputs": value.get("inputs", []),
                "outputs": value.get("outputs", []),
                "attributes": value.get("attributes", {}),
                "columns": value.get("columns", []),
                "model": model_path if model_path in parts else None,
            }
            ops.append(op)
            for slot, column in enumerate(op["inputs"]):
                if column not in latest:
                    inputs.append(column)
                    latest[column] = len(columns)
                    columns.append({"index": len(columns), "name": column, "type": None, "shape": None})
                    if schema:
                        issues.append(f"{path}: unresolved column {column!r}")
                previous = producers.get(column)
                edges.append(
                    {
                        "producer": previous,
                        "tensor": column,
                        "tensor_index": latest[column],
                        "consumer": index,
                        "input": slot,
                    }
                )
                if previous is not None:
                    consumed_versions.add((column, previous))
            for column in op["outputs"]:
                latest[column] = len(columns)
                columns.append({"index": len(columns), "name": column, "type": None, "shape": None, "producer": index})
                producers[column] = index
                outputs[column] = index
        return {
            "inputs": inputs,
            "outputs": [name for name, idx in outputs.items() if (name, idx) not in consumed_versions],
            "nodes": ops,
            "tensors": columns,
            "edges": edges,
            "pipeline": pipeline,
            "issues": issues,
        }
