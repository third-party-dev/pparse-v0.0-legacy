"""NNabla graph and lazy tensor views."""

from __future__ import annotations

import json
import struct
from functools import lru_cache
from importlib.resources import files
from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.hdf5 import Hdf5

from thirdparty.pparse.lazy.nnabla.meta import MODULE


def _text_value(item):
    kind, raw = item["kind"], item["value"]
    if kind == "integer" and len(raw) <= 24:
        digits = raw.lstrip("-")
        base = 16 if digits.lower().startswith("0x") else 8 if digits.startswith("0") else 10
        return int(raw, base)
    if kind == "float":
        return float(raw.rstrip("fF"))
    if kind == "identifier":
        if raw in ("true", "false"):
            return raw == "true"
        if raw.lower() in ("inf", "-inf", "infinity", "-infinity", "nan"):
            return float(raw)
    return raw


class Message:
    """Access the ordered fields of either protobuf parse tree."""

    def __init__(self, node, encoding):
        self.node = node
        self.encoding = encoding
        self.fields = {}
        if encoding == "text":
            for item in node.value:
                if item["kind"] == "list":
                    values = [_text_value(entry) for entry in item["value"].value]
                else:
                    values = [_text_value(item)]
                self.fields.setdefault(item["name"], []).extend(values)
        else:
            for key, value in node.value.items():
                self.fields[key] = value if isinstance(value, list) else [value]

    def values(self, key):
        return self.fields.get(key, [])

    def first(self, key, default=None):
        entries = self.values(key)
        return self.decode(entries[0]) if entries else default

    def messages(self, key):
        return [Message(value, self.encoding) for value in self.values(key) if isinstance(value, pparse.Node)]

    def shape(self):
        shapes = self.messages("shape")
        if not shapes:
            return []
        result = []
        for value in shapes[0].values("dim"):
            result.extend(value.value if isinstance(value, pparse.Node) else [value])
        return result

    def decode(self, value):
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        if isinstance(value, pparse.Node):
            contents = value.value
            if self.encoding == "text" or isinstance(contents, dict):
                return Message(value, self.encoding).attributes()
            return contents
        return value

    def attributes(self):
        return {key: [self.decode(item) for item in values] for key, values in self.fields.items()}


class Tensor(pparse.Tensor):
    def __init__(self, record, chunks=(), hdf=None, order="<"):
        self.record = record
        self.chunks = chunks
        self.hdf = hdf
        self.order = order

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return self.record["shape"]

    def get_data_bytes(self):
        if self.record.get("kind") == "missing":
            raise ValueError(f"NNabla parameter {self.record['name']!r} has no stored data")
        if self.hdf is not None:
            raw = self.hdf.read(self.record["path"])
        elif self.chunks and isinstance(self.chunks[0], pparse.Node):
            pparse.memory.admit(self.record["nbytes"], "NNabla tensor")
            raw = b"".join(bytes(node.value) for node in self.chunks)
        else:
            pparse.memory.admit(self.record["nbytes"], "NNabla text tensor")
            raw = struct.pack(f"<{len(self.chunks)}f", *self.chunks)
        if len(raw) != self.record["nbytes"]:
            raise ValueError(f"NNabla tensor {self.record['name']!r} has an invalid data extent")
        return raw

    def as_numpy(self):
        import numpy as np

        if self.hdf is not None:
            return self.hdf.array(self.record["path"])
        kind = self.get_type()
        raw = self.get_data_bytes()
        if kind == "SIGN":
            values = np.unpackbits(np.frombuffer(raw, dtype="u1"), bitorder="little")[: self.record["elem_count"]]
        else:
            dtype = {"F32": "f4", "I16": "i2", "I8": "i1"}[kind]
            values = np.frombuffer(raw, dtype=self.order + dtype)
        return values.reshape(self.get_shape())

    def as_array(self):
        return self.as_numpy().tolist()


def _parameter(message):
    shape = message.shape()
    chunks = message.values("data")
    name = message.first("variable_name")
    if not name or any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError("invalid NNabla parameter name or shape")
    count = prod(shape)
    declared = sum(chunk.length() if isinstance(chunk, pparse.Node) else 4 for chunk in chunks)
    record = {
        "name": name,
        "type": "F32",
        "shape": shape,
        "elem_count": count,
        "nbytes": count * 4,
        "declared_nbytes": declared,
        "need_grad": bool(message.first("need_grad", False)),
    }
    if count * 4 != declared:
        record["error"] = "shape and stored float count disagree"
    if chunks and isinstance(chunks[0], pparse.Node):
        _, base, _ = source_window(message.node.ctx().parser().source())
        record["offset"] = chunks[0].tell() - base
        record["spans"] = [{"offset": chunk.tell() - base, "length": chunk.length()} for chunk in chunks]
    return Tensor(record, chunks)


def _hdf_parameters(document):
    root = document["root"]
    extraction = root.ctx().parser().source()
    view = Hdf5(extraction=extraction)
    # Hdf5 normally uses "hdf5" as its result key; this result belongs to NNabla.
    view.RESULT_KEY = root.ctx().parser().id()
    _, base, _ = source_window(extraction)
    for dataset in view.datasets():
        dtype, shape = dataset.dtype, dataset.shape
        if dtype is None or not dtype.get("name") or shape is None:
            continue
        count = prod(shape)
        attrs = view.attrs(dataset.path)
        record = {
            "name": dataset.path.lstrip("/"),
            "path": dataset.path,
            "type": dtype["name"],
            "shape": shape,
            "elem_count": count,
            "nbytes": count * dtype["size"],
            "source": document["name"],
            "index": attrs.get("index"),
            "need_grad": attrs.get("need_grad"),
        }
        if dataset.ranges is not None:
            record["spans"] = [{"offset": offset - base, "length": length} for offset, length in dataset.ranges]
        yield Tensor(record, hdf=view, order=dtype["order"])


@lru_cache(maxsize=1)
def _ops():
    return json.loads((files("thirdparty.pparse.data") / "nnabla-nnb-ops.json").read_text())


def _edges(graph, initializers):
    tensors = {variable["name"]: variable["index"] for variable in graph["tensors"]}
    producers = {}
    edges = []
    errors = []
    available = set(graph["inputs"]) | initializers
    for op in graph["nodes"]:
        for slot, name in enumerate(op["inputs"]):
            if name not in tensors or name not in available and name not in producers:
                errors.append(f"{op['name']}: unresolved input {name!r}")
            edges.append(
                {"producer": producers.get(name), "tensor": tensors.get(name), "consumer": op["index"], "input": slot}
            )
        for name in op["outputs"]:
            if name not in tensors:
                errors.append(f"{op['name']}: undeclared output {name!r}")
            producers[name] = op["index"]
    for name in graph["outputs"]:
        if name not in producers and name not in available:
            errors.append(f"unresolved graph output {name!r}")
    graph.update(edges=edges, issues=errors)
    return graph


def _nn_graph(network, binding, group):
    tensors = [
        {
            "index": i,
            "name": item.first("name"),
            "type": item.first("type"),
            "shape": item.shape(),
            "repeat_id": [item.decode(value) for value in item.values("repeat_id")],
        }
        for i, item in enumerate(network.messages("variable"))
    ]
    nodes = [
        {
            "index": i,
            "name": item.first("name"),
            "op_type": item.first("type"),
            "inputs": [item.decode(value) for value in item.values("input")],
            "outputs": [item.decode(value) for value in item.values("output")],
            "attributes": {
                key: [item.decode(value) for value in values]
                for key, values in item.fields.items()
                if key not in ("name", "type", "input", "output")
            },
        }
        for i, item in enumerate(network.messages("function"))
    ]
    initializers = {item["name"] for item in tensors if item["type"] == "Parameter"}
    consumed = {name for node in nodes for name in node["inputs"]}
    produced = {name for node in nodes for name in node["outputs"]}
    if binding is None:
        inputs = [item["name"] for item in tensors if item["name"] in consumed - produced - initializers]
        outputs = [item["name"] for item in tensors if item["name"] in produced - consumed]
    else:
        inputs = [
            item.first("variable_name")
            for key in ("data_variable", "generator_variable")
            for item in binding.messages(key)
        ]
        outputs = [
            item.first("variable_name")
            for key in ("output_variable", "loss_variable", "monitor_variable")
            for item in binding.messages(key)
        ]
    return _edges(
        {
            "name": binding.first("name") if binding else network.first("name"),
            "network": network.first("name"),
            "kind": group,
            "nodes": nodes,
            "tensors": tensors,
            "inputs": inputs,
            "outputs": outputs,
            "batch_size": network.first("batch_size"),
            "repeat_info": [item.attributes() for item in network.messages("repeat_info")],
        },
        initializers,
    )


class Nnabla(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "nnabla"
    DEFAULT_NAME = "unnamed.nntxt"

    def parser_options(self, fname):
        return {"companions": True}

    def _messages(self):
        for document in self.root_node().value.get("documents", []):
            if document["encoding"] != "hdf5":
                yield Message(document["root"], document["encoding"])

    def metadata(self):
        result = dict(self.root_node().value.get("metadata", {}))
        for document in self._messages():
            version = document.first("version")
            if version is not None:
                result["protobuf_version"] = version
            for config in document.messages("global_config"):
                result["global_config"] = config.attributes()
        return result

    def tensors(self):
        root = self.root_node().value
        if root.get("format") == "nnb":
            order = root["metadata"]["byte_order"]
            return {
                value["name"]: Tensor(value, [value["data"]], order=order)
                for value in root["variables"]
                if "data" in value
            }
        tensors = {}
        for document in self._messages():
            for parameter in document.messages("parameter"):
                tensor = _parameter(parameter)
                tensors[tensor.record["name"]] = tensor
        for document in root.get("documents", []):
            if document["encoding"] == "hdf5":
                tensors.update((tensor.record["name"], tensor) for tensor in _hdf_parameters(document))
        for document in self._messages():
            for network in document.messages("network"):
                for variable in network.messages("variable"):
                    name = variable.first("name")
                    if variable.first("type") == "Parameter" and name not in tensors:
                        tensors[name] = Tensor(
                            {"name": name, "shape": variable.shape(), "type": None, "kind": "missing", "nbytes": None}
                        )
        return tensors

    def tensor(self, name):
        return self.tensors()[name]

    def graphs(self):
        root = self.root_node().value
        if root.get("format") == "nnb":
            tensors = [{key: item[key] for key in ("index", "name", "shape", "type")} for item in root["variables"]]
            nodes = [
                {
                    "index": item["index"],
                    "name": str(item["index"]),
                    "type_id": item["type_id"],
                    "op_type": _ops().get(str(item["type_id"]), f"op_{item['type_id']}"),
                    "inputs": list(map(str, item["inputs"])),
                    "outputs": list(map(str, item["outputs"])),
                    "attributes": {
                        "implementation": item["implementation"],
                        **{key: item[key] for key in ("argument_code", "arguments", "argument_bytes", "argument_issues") if key in item},
                    },
                }
                for item in root["functions"]
            ]
            return [
                _edges(
                    {
                        "name": "NNB",
                        "tensors": tensors,
                        "nodes": nodes,
                        "inputs": list(map(str, root["inputs"])),
                        "outputs": list(map(str, root["outputs"])),
                    },
                    {v["name"] for v in root["variables"] if v["data_index"] >= 0},
                )
            ]
        graphs = []
        messages = list(self._messages())
        bindings = [
            (key, binding)
            for model in messages
            for key in ("executor", "optimizer", "monitor")
            for binding in model.messages(key)
        ]
        for model in messages:
            for network in model.messages("network"):
                name = network.first("name")
                matches = [(key, binding) for key, binding in bindings if binding.first("network_name") == name]
                graphs.extend(_nn_graph(network, binding, key) for key, binding in matches or [("network", None)])
        return graphs
