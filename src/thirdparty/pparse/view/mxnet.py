"""Read MXNet tensors and derive the Symbol graph from its JSON parse tree."""

from __future__ import annotations

from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.mxnet import EPOCH, MODULE, SYMBOL_SUFFIX, matching_params, probe
from thirdparty.pparse.lib.container import DirectoryExtraction, GroupExtraction, sample_reader
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.numpy import Numpy


class MxnetTensor(pparse.Tensor):
    def __init__(self, name: str, record: dict) -> None:
        self.name = name
        self.record = record

    def get_type(self) -> str:
        return self.record["type"]

    def get_shape(self) -> list[int]:
        return list(self.record["shape"])

    def get_data_bytes(self) -> bytes:
        return bytes(self.record["data"].value)

    def as_array(self):
        return self.as_numpy().tolist()

    def as_numpy(self):
        """Return stored values. Sparse index arrays are available through aux()."""
        import numpy

        name = self.get_type()
        dtype = self.STTYPE_NP_MAP.get(name) or self.STTYPE_STRUCT.get(name)
        if dtype is None:
            raise ValueError(f"NumPy conversion is unavailable for MXNet dtype {name}")
        return numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype(dtype).newbyteorder("<")).reshape(
            self.record.get("stored_shape", self.record["shape"])
        )

    def aux(self) -> list[MxnetTensor]:
        return [MxnetTensor(item["name"], item) for item in self.record.get("aux", [])]


def _file(path: Path) -> pparse.BytesExtraction:
    return pparse.BytesExtraction(str(path), reader=pparse.Range.open_ended(pparse.FileData(path=str(path)).open()))


class Mxnet(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "mxnet"
    DEFAULT_NAME = "unnamed.params"

    def open_fpath(self, fpath: str, recursion: pparse.RecursionControl | None = None) -> Mxnet:
        path = Path(fpath)
        if path.name.lower().endswith(SYMBOL_SUFFIX):
            symbol = path
            candidates = [
                path.with_name(name) for name in matching_params(path.name, (x.name for x in path.parent.iterdir()))
            ]
        elif matched := EPOCH.fullmatch(path.name):
            symbol = path.with_name(matched[1] + SYMBOL_SUFFIX)
            candidates = [path] if symbol.is_file() else []
        else:
            return super().open_fpath(fpath, recursion)

        for candidate in candidates:
            if not candidate.is_file():
                continue
            params = _file(candidate)
            reader = params.open()
            sample = sample_reader(candidate.name, str(candidate), reader, reader.final_length(), 4096, 4096)
            if probe(sample) is None:
                continue
            directory = DirectoryExtraction(str(symbol.parent))
            anchor = directory.add_child(_file(symbol))
            directory.add_child(params)
            self._extraction = directory.add_child(GroupExtraction(anchor, {"params": params}))
            self.errors = []
            try:
                factory = pparse.default_registry().parser(MODULE)
                factory()(self._extraction).new_result_root().load(recursion=recursion)
            except pparse.EndOfDataException as error:
                self._record(error)
            except Exception as error:
                self._record(error)
                if not self.tolerant:
                    raise
            return self
        return super().open_fpath(fpath, recursion)

    def _params(self) -> pparse.Node | None:
        root = self.root_node()
        return root.value.get("params") if root.value.get("format") == "symbol" else root

    def tensors(self) -> list[MxnetTensor]:
        root = self._params()
        if root is None:
            return []
        values = root.load().value
        if values.get("format") == "npz":
            archive = values["numpy"].load()
            view = Numpy(archive.ctx().parser().source(), tolerant=self.tolerant)
            return [view.tensor(name) for name in view.array_names()]
        names = values.get("names", [])
        return [
            MxnetTensor(names[index] if index < len(names) else str(index), tensor.value)
            for index, tensor in enumerate(values.get("tensors", []))
            if tensor.is_complete() and tensor.value.get("kind") == "tensor"
        ]

    def tensor(self, name: str):
        for tensor in self.tensors():
            if tensor.name == name:
                return tensor
        raise KeyError(name)

    def _symbol(self) -> dict:
        node = self.root_node().value.get("symbol")
        if node is None:
            raise ValueError("The checkpoint has no Symbol JSON")
        value = _plain(node.load())
        if not isinstance(value, dict) or not all(
            isinstance(value.get(key), list) for key in ("nodes", "arg_nodes", "heads")
        ):
            raise pparse.UnsupportedFormatException("JSON does not describe an MXNet Symbol")
        return value

    def metadata(self) -> dict:
        if self.root_node().value.get("format") != "symbol":
            return {}
        attrs = self._symbol().get("attrs", {})
        return attrs if isinstance(attrs, dict) else {}

    def graph(self) -> dict:
        bindings = {}
        for tensor in self.tensors():
            name = tensor.name
            variable = name.split(":", 1)[1] if name.startswith(("aux:", "arg:")) else name
            bindings.setdefault(variable, []).append(name)
        return _graph(self._symbol(), bindings)


def _plain(value, depth=0):
    while isinstance(value, pparse.Node):
        value = value.value
    if depth > 128:
        raise pparse.UnsupportedFormatException("MXNet Symbol JSON nesting exceeds the view limit")
    if isinstance(value, dict):
        return {key: _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, depth + 1) for item in value]
    return value


def _graph(symbol: dict, bindings: dict, depth: int = 0) -> dict:
    """Keep edge identities as (node index, output index), preserving input order."""
    if depth > 32:
        raise pparse.UnsupportedFormatException("MXNet Symbol subgraph nesting exceeds the view limit")
    nodes = symbol.get("nodes")
    if not isinstance(nodes, list) or any(not isinstance(node, dict) for node in nodes):
        raise pparse.UnsupportedFormatException("MXNet Symbol nodes are not objects")
    n = len(nodes)
    result = {"nodes": [], "inputs": [], "outputs": [], "edges": [], "errors": []}
    errors = result["errors"]

    ptr = symbol.get("node_row_ptr")
    counts = None
    if ptr is not None:
        if (
            isinstance(ptr, list)
            and len(ptr) == n + 1
            and all(type(x) is int for x in ptr)
            and ptr[0] == 0
            and all(a <= b for a, b in zip(ptr, ptr[1:]))
        ):
            counts = [b - a for a, b in zip(ptr, ptr[1:])]
        else:
            errors.append("invalid node_row_ptr")

    def refs(entries, label):
        if not isinstance(entries, list):
            errors.append(f"{label} is not a list")
            return []
        resolved = []
        for slot, ref in enumerate(entries):
            if not isinstance(ref, list) or len(ref) not in (2, 3) or any(type(x) is not int for x in ref):
                errors.append(f"invalid {label}[{slot}]")
                continue
            producer, port = ref[:2]
            if not 0 <= producer < n or port < 0 or (counts is not None and port >= counts[producer]):
                errors.append(f"out-of-range {label}[{slot}]")
                continue
            resolved.append(
                {"node": producer, "output": port, "version": ref[2] if len(ref) == 3 else None, "slot": slot}
            )
        return resolved

    edge_map = {}

    def edge(ref):
        key = (ref["node"], ref["output"])
        return edge_map.setdefault(key, {"node": key[0], "output": key[1], "consumers": [], "graph_output": False})

    for index, node in enumerate(nodes):
        name = node.get("name")
        op = node.get("op")
        inputs = refs(node.get("inputs", []), f"node {index} inputs")
        for ref in inputs:
            edge(ref)["consumers"].append({"node": index, "input": ref["slot"], "version": ref["version"]})
        named = bindings.get(name, []) if op == "null" and isinstance(name, str) else []
        deps = node.get("control_deps", [])
        if not isinstance(deps, list) or any(type(dep) is not int or not 0 <= dep < n for dep in deps):
            errors.append(f"invalid control dependencies at node {index}")
        subgraphs = node.get("subgraphs", [])
        if not isinstance(subgraphs, list) or any(not isinstance(item, dict) for item in subgraphs):
            raise pparse.UnsupportedFormatException(f"Invalid MXNet subgraphs at node {index}")
        if not isinstance(op, str) or op == "tvm_op" or not isinstance(name, str):
            errors.append(f"invalid MXNet operator or name at node {index}")
        result["nodes"].append(
            {
                "index": index,
                "name": name,
                "op_type": op,
                "inputs": inputs,
                "output_count": None if counts is None else counts[index],
                "parameters": named,
                "attributes": node.get("attrs", node.get("attr", node.get("param", {}))),
                "control_deps": deps,
                "subgraphs": [_graph(item, {}, depth + 1) for item in subgraphs],
            }
        )

    args = symbol.get("arg_nodes", [])
    if not isinstance(args, list):
        errors.append("arg_nodes is not a list")
        args = []
    for index in args:
        if type(index) is not int or not 0 <= index < n or nodes[index].get("op") != "null":
            errors.append("invalid argument node index")
        elif not result["nodes"][index]["parameters"]:
            result["inputs"].append(index)

    result["outputs"] = refs(symbol.get("heads", []), "graph heads")
    for output in result["outputs"]:
        edge(output)["graph_output"] = True
    result["edges"] = [edge_map[key] for key in sorted(edge_map)]
    return result
