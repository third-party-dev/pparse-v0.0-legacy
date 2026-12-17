"""Inspect the data and graph carried by TVM artifacts without loading kernels."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tvm import CACHE_NAMES, MAX_CACHE_JSON, MODULE, cache_members, configure_pparser
from thirdparty.pparse.lazy.tvm.state import PARAMS, TvmData
from thirdparty.pparse.lib.container import DirectoryExtraction, GroupExtraction
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.elf import Elf
from thirdparty.pparse.view.mxnet import _plain

CACHE_DTYPES = {"bool": "BOOL", "bfloat16": "BF16"}
for prefix, canonical, widths in (
    ("float", "F", (16, 32, 64)),
    ("int", "I", (8, 16, 32, 64)),
    ("uint", "U", (8, 16, 32, 64)),
):
    CACHE_DTYPES.update({f"{prefix}{width}": f"{canonical}{width}" for width in widths})


def _file(path):
    return pparse.BytesExtraction(str(path), reader=pparse.Range.open_ended(pparse.FileData(path=str(path)).open()))


class TvmTensor(pparse.Tensor):
    def __init__(self, record):
        self.record = record
        self.name = record["name"]

    def get_shape(self):
        return list(self.record["shape"])

    def get_type(self):
        return self.record["type"]

    def get_data_bytes(self):
        data = self.record["data"]
        if not isinstance(data, pparse.Node):
            raise pparse.EndOfDataException(f"TVM tensor {self.name!r} has no available data range")
        return bytes(data.value)

    def as_numpy(self):
        import numpy

        name = self.get_type()
        if (self.record.get("encoding") == "f32-to-bf16" and name == "F32") or name == "BF16":
            data = numpy.frombuffer(self.get_data_bytes(), "<u2").astype("uint32")
            return (data << 16).view("float32").reshape(self.get_shape())
        dtype = self.STTYPE_NP_MAP.get(name) or self.STTYPE_STRUCT.get(name)
        if dtype is None or self.record.get("size_matches") is False:
            raise ValueError(f"TVM tensor {self.name!r} cannot be represented as a NumPy array")
        return numpy.frombuffer(self.get_data_bytes(), numpy.dtype(dtype).newbyteorder("<")).reshape(self.get_shape())

    def as_array(self):
        return self.as_numpy().tolist()


class Tvm(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "tvm"
    DEFAULT_NAME = "unnamed.params"

    def open_fpath(self, fpath, recursion=None):
        path = Path(fpath)
        if path.name in CACHE_NAMES and path.stat().st_size <= MAX_CACHE_JSON:
            try:
                names = cache_members(json.loads(path.read_bytes()))
            except (ValueError, RecursionError):
                names = set()
            paths = {name: path.with_name(name) for name in names}
        elif path.suffix == ".json":
            params = path.with_suffix(".params")
            paths = {"params": params} if params.is_file() and _file(params).open().peek(8) == PARAMS else {}
        else:
            paths = {}
        available = {name: child for name, child in paths.items() if child.is_file() and not child.is_symlink()}
        if not available:
            return super().open_fpath(fpath, recursion)
        directory = DirectoryExtraction(str(path.parent))
        anchor = directory.add_child(_file(path))
        members = {name: directory.add_child(_file(child)) for name, child in available.items()}
        self._extraction = directory.add_child(GroupExtraction(anchor, members))
        self.errors = []
        try:
            configure_pparser()(self._extraction).new_result_root().load(recursion=recursion)
        except pparse.EndOfDataException as error:
            self._record(error)
        except Exception as error:
            self._record(error)
            if not self.tolerant:
                raise
        return self

    def _value(self):
        return self.root_node().value

    def _document(self):
        roots = self._value()
        child = roots.get("json")
        if roots.get("format") == "blob":
            child = next((m.value["graph"] for m in roots["modules"] if isinstance(m, pparse.Node)), None)
        return _plain(child.load()) if child is not None else {}

    def metadata(self):
        value = self._value()
        if value.get("format") == "vm":
            return {key: value[key] for key in ("version", "layout")}
        return self._document().get("metadata", {})

    def tensors(self):
        value = self._value()
        kind = value.get("format")
        if kind == "elf":
            child = self.module_blob()
            return [] if child is None else child.tensors()
        if kind == "vm":
            nodes = [constant["tensor"] for constant in value["constants"] if "tensor" in constant]
        elif kind == "blob":
            nodes = [tensor for m in value["modules"] if isinstance(m, pparse.Node) for tensor in m.value["tensors"]]
        elif kind == "json":
            params = value.get("params")
            if params is None:
                return self._cache_tensors()
            nodes = params.load().value["tensors"]
        else:
            nodes = value.get("tensors", [])
        return [TvmTensor(node.value) for node in nodes if node.is_complete()]

    def _cache_tensors(self):
        root = self.root_node()
        document = self._document()
        safe_names = cache_members(document)
        if not safe_names:
            return []
        members = root.ctx().parser().members()
        result = []
        for shard in document["records"]:
            if (
                not isinstance(shard, dict)
                or not isinstance(shard.get("dataPath"), str)
                or shard["dataPath"] not in safe_names
            ):
                continue
            reference = shard["dataPath"]
            source = members.get(reference)
            window = SourceWindow(source) if source is not None else None
            actual = window.remaining(window.start) if window is not None else None
            declared = shard.get("nbytes")
            for item in shard["records"]:
                if not isinstance(item, dict):
                    continue
                offset, length = item.get("byteOffset"), item.get("nbytes")
                shape, name, dtype = item.get("shape"), item.get("name"), item.get("dtype")
                if (
                    not isinstance(name, str)
                    or not isinstance(dtype, str)
                    or not isinstance(shape, list)
                    or any(type(dim) is not int or dim < 0 for dim in shape)
                    or type(offset) is not int
                    or type(length) is not int
                    or min(offset, length) < 0
                ):
                    continue
                encoding = item.get("format")
                type_name = CACHE_DTYPES.get(dtype)
                width = self._cache_width(dtype, encoding, type_name)
                expected = None if width is None else width * math.prod(shape)
                record = {
                    "name": name,
                    "shape": shape,
                    "type": type_name,
                    "dtype": dtype,
                    "encoding": encoding,
                    "data_file": reference,
                    "offset": offset,
                    "nbytes": length,
                    "elem_count": math.prod(shape),
                    "size_matches": None if expected is None else expected == length,
                }
                if actual is not None and type(declared) is int and offset + length <= min(actual, declared):
                    reader = pparse.Range(window.data.open(window.start + offset), length)
                    record["data"] = root.ctx().parser().new_node(root, reader=reader, state=TvmData)
                else:
                    record["data"] = {
                        "kind": "missing",
                        "name": name,
                        "reference": reference,
                        "offset": offset,
                        "length": length,
                        "evidence": "shard missing or extent outside shard",
                    }
                result.append(TvmTensor(record))
        return result

    @staticmethod
    def _cache_width(dtype, encoding, name):
        if encoding not in ("raw", "f32-to-bf16"):
            return None
        return 2 if encoding == "f32-to-bf16" and dtype == "float32" else pparse.Tensor.STTYPE_SIZE.get(name)

    def module_blob(self):
        value = self._value()
        if value.get("format") != "elf":
            raise ValueError("TVM module blob lookup requires ELF input")
        value["elf"].load(recursion=pparse.RecursionControl(max_depth=3))
        reader = Elf(extraction=self._extraction).symbol_reader("__tvm_dev_mblob")
        if reader is None:
            return None
        name = f"{self._extraction.name()}/__tvm_dev_mblob"
        child = next((c for c in self._extraction.children() if c.name() == name), None)
        if child is None:
            child = pparse.BytesExtraction.child_of(self._extraction, name, reader)
            configure_pparser(blob=True)(child).new_result_root().load()
        return Tvm(extraction=child, tolerant=self.tolerant)

    def graph(self):
        value = self._value()
        if value.get("format") == "vm":
            return self._vm()
        if value.get("format") == "elf":
            child = self.module_blob()
            return {} if child is None else child.graph()
        return graph_executor(self._document(), {tensor.name for tensor in self.tensors()})

    def _vm(self):
        value = self._value()
        functions = [node.value for node in value["functions"]]
        result = {"functions": functions, "instructions": [], "errors": []}
        if "instruction_words" not in value:
            return result
        offsets = [word for (word,) in struct.iter_unpack("<q", value["instruction_offsets"]["data"].value)]
        words = value["instruction_words"]["data"].value
        nwords = len(words) // 8
        starts = [*offsets, nwords]
        if starts[0] != 0 or any(not 0 <= a < b <= nwords for a, b in zip(starts, starts[1:])):
            raise pparse.UnsupportedFormatException("Invalid TVM VM instruction extents")
        for index, (start, end) in enumerate(zip(starts, starts[1:])):
            opcode, *operands = struct.unpack_from(f"<{end - start}q", words, start * 8)
            name = {1: "Call", 2: "Ret", 3: "Goto", 4: "If"}.get(opcode, "unknown")
            entry = {"index": index, "op_type": name, "opcode": opcode, "operands": operands}
            if opcode == 1 and len(operands) >= 3:
                function = operands[1]
                if 0 <= function < len(functions) and operands[2] == len(operands) - 3:
                    entry["function"] = functions[function]["name"]
                else:
                    result["errors"].append(f"invalid Call at {index}")
            elif opcode == 1 or opcode in (2, 3, 4) and len(operands) != (2 if opcode == 4 else 1):
                result["errors"].append(f"invalid instruction length at {index}")
            elif opcode in (3, 4):
                target = index + operands[-1]
                entry["target"] = target
                if not 0 <= target < len(offsets):
                    result["errors"].append(f"invalid branch target at {index}")
            result["instructions"].append(entry)
        return result


def graph_executor(doc, parameters):
    if not isinstance(doc, dict) or "nodes" not in doc:
        return {}
    nodes, rows, attrs = (doc.get(key) for key in ("nodes", "node_row_ptr", "attrs"))
    if (
        not isinstance(nodes, list)
        or any(not isinstance(node, dict) for node in nodes)
        or not isinstance(rows, list)
        or len(rows) != len(nodes) + 1
        or any(type(row) is not int for row in rows)
        or rows[0] != 0
        or any(a > b for a, b in zip(rows, rows[1:]))
        or not isinstance(attrs, dict)
    ):
        raise pparse.UnsupportedFormatException("Invalid TVM Graph Executor entry index")
    fields = {}
    for key in ("shape", "dltype", "storage_id", "device_index"):
        entry = attrs.get(key)
        if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[1], list) and len(entry[1]) == rows[-1]:
            fields[key] = entry[1]
        elif key != "device_index":
            raise pparse.UnsupportedFormatException(f"Invalid TVM Graph Executor {key} array")
    tensors = [{key: items[i] for key, items in fields.items()} for i in range(rows[-1])]
    graph = {"nodes": [], "tensors": tensors, "inputs": [], "outputs": [], "edges": [], "errors": []}

    def refs(values, label):
        if not isinstance(values, list):
            graph["errors"].append(f"invalid {label}")
            return []
        result = []
        for slot, ref in enumerate(values):
            if isinstance(ref, list) and len(ref) in (2, 3) and all(type(v) is int for v in ref):
                source, output = ref[:2]
                if 0 <= source < len(nodes) and 0 <= output < rows[source + 1] - rows[source]:
                    result.append(
                        {
                            "node": source,
                            "output": output,
                            "tensor": rows[source] + output,
                            "version": ref[2] if len(ref) == 3 else 0,
                            "slot": slot,
                        }
                    )
                    continue
            graph["errors"].append(f"invalid {label}[{slot}]")
        return result

    for i, node in enumerate(nodes):
        name, op = node.get("name"), node.get("op")
        attributes = node.get("attrs", node.get("attr", {}))
        if op not in ("null", "tvm_op") or not isinstance(name, str) or not isinstance(attributes, dict):
            raise pparse.UnsupportedFormatException(f"Invalid TVM graph node {i}")
        edges = refs(node.get("inputs", []), f"node {i} inputs")
        outputs = list(range(rows[i], rows[i + 1]))
        initializer = op == "null" and name in parameters
        graph["nodes"].append(
            {
                "index": i,
                "name": name,
                "op_type": attributes.get("func_name", op),
                "inputs": edges,
                "outputs": outputs,
                "attributes": attributes,
                "initializer": name if initializer else None,
            }
        )
        for edge in edges:
            graph["edges"].append(
                {"producer": edge["node"], "tensor": edge["tensor"], "consumer": i, "input": edge["slot"]}
            )
        for slot, tensor in enumerate(outputs):
            tensors[tensor].update(index=tensor, name=name if len(outputs) == 1 else f"{name}:{slot}")
    args = doc.get("arg_nodes")
    if not isinstance(args, list):
        raise pparse.UnsupportedFormatException("Invalid TVM graph arguments")
    for arg in args:
        if type(arg) is not int or not 0 <= arg < len(nodes) or nodes[arg].get("op") != "null":
            graph["errors"].append("invalid TVM argument node")
        elif graph["nodes"][arg]["initializer"] is None:
            graph["inputs"].extend(graph["nodes"][arg]["outputs"])
    graph["outputs"] = refs(doc.get("heads"), "graph outputs")
    return graph
