"""Inspect RKNN graph-local tensors and edges without executing model code."""

from __future__ import annotations

import math
import struct
from bisect import bisect_right
from collections import Counter

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rknn import MODULE
from thirdparty.pparse.lazy.rknn.command_layout import COMMAND_WORD, LEGACY_WORD, MAX_COMMAND_REFERENCES
from thirdparty.pparse.lazy.rknn.state import Bad, plain, vector
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View

# File enum, not the runtime API enum (FORMAT-rknn.md).
DTYPES = {
    1: "F32",
    2: "U8",
    3: "I8",
    4: "U16",
    5: "I16",
    6: "I32",
    7: "I64",
    9: "BOOL",
    10: "F16",
    11: "F64",
    12: "U32",
    13: "U64",
    14: "C64",
    15: "C128",
    16: "BF16",
}
LEGACY = {"UINT8": "U8", "INT8": "I8", "INT32": "I32", "FLOAT16": "F16", "FLOAT32": "F32"}


class RknnTensor(pparse.Tensor):
    def __init__(self, record):
        self.record = record
        self.name = record["name"]

    def get_type(self):
        return self.record["type"]

    def get_shape(self):
        return self.record["shape"]

    def get_data_bytes(self):
        data = self.record.get("data")
        if data is None:
            raise pparse.EndOfDataException(f"RKNN {self.name!r} has no stored data")
        return bytes(data.value)

    def as_numpy(self):
        """Return the physical array only when the stored extent agrees."""
        import numpy

        dtype = self.STTYPE_NP_MAP.get(self.get_type()) or self.STTYPE_STRUCT.get(self.get_type())
        shape = self.record.get("physical_shape") or self.get_shape()
        if not dtype or not shape or self.record.get("physical_nbytes") != self.record["nbytes"]:
            raise ValueError("Unknown or incompatible RKNN storage layout")
        return numpy.frombuffer(self.get_data_bytes(), numpy.dtype(dtype).newbyteorder("<")).reshape(shape)

    def as_array(self):
        return self.as_numpy().tolist()


def _storage(record, span, data):
    shape = record["shape"]
    physical = record.get("physical_shape") or shape
    width = pparse.Tensor.STTYPE_SIZE.get(record["type"])
    count = math.prod(shape) if shape else None
    length = span["length"] if span else None
    physical_size = math.prod(physical) * width if physical and width else None
    record.update(
        elem_count=count,
        logical_nbytes=count * width if count is not None and width else None,
        physical_nbytes=physical_size,
        offset=span["offset"] if span else None,
        nbytes=length,
        data=data if length else None,
    )
    if length is not None:
        record["size_matches"] = length == record.get("declared_size", physical_size)
        record["physical_matches"] = length == physical_size if physical_size is not None else None
    return RknnTensor(record)


def _quant(fields):
    words = {key: list(vector(fields, key)) for key in ("low", "high", "scale", "zero_point")}
    result = {"granularity": fields.get("granularity"), "type": fields.get("quant_type"), "words": words}
    if result["type"] == "int8" and result["granularity"] == "layer" and all(len(v) == 1 for v in words.values()):
        for key, values in words.items():
            result[key] = struct.unpack("<i" if key == "zero_point" else "<f", struct.pack("<I", values[0]))[0]
    return result


def _records(obj, key):
    rows = obj.get(key, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise Bad(f"Invalid RKNN JSON {key}")
    return rows


def _id(value):
    if type(value) is not int or value < 0:
        raise Bad("Invalid RKNN JSON index")
    return value


def _json_tensors(graph, constants):
    result = []
    for kind in ("norm_tensor", "const_tensor", "virtual_tensor"):
        for i, t in enumerate(_records(graph, kind)):
            dtype = t.get("dtype", {})
            shape = t.get("size", [])
            if (
                not isinstance(dtype, dict)
                or not isinstance(shape, list)
                or len(shape) > 64
                or any(type(x) is not int or not 0 <= x <= 0xFFFFFFFF for x in shape)
            ):
                raise Bad("Invalid RKNN JSON tensor")
            key = _id(t.get("tensor_id", i))
            typ = str(dtype.get("vx_type", "")).removeprefix("VSI_NN_TYPE_")
            record = {
                "index": len(result),
                "name": t.get("url") or f"{kind}:{key}",
                "kind": kind,
                "tensor_id": key,
                "shape": shape,
                "type": LEGACY.get(typ),
                "quantization": dtype,
            }
            if kind == "virtual_tensor":
                record.update(node_id=_id(t.get("node_id")), output_port=_id(t.get("output_port")))
            span = constants[i] if kind == "const_tensor" and i < len(constants) else None
            result.append(_storage(record, span, span["data"] if span else None))
    return result


def _edges(graph, tensors):
    producers = {}
    errors = graph["errors"]

    def valid(i):
        if 0 <= i < len(tensors):
            return True
        if i != -1:
            errors.append(f"invalid tensor {i}")
        return False

    for i in graph["inputs"] + graph["outputs"]:
        valid(i)
    for node in graph["nodes"]:
        for port, i in enumerate(node["outputs"]):
            if valid(i):
                if i in producers:
                    errors.append(f"multiple producers for tensor {i}")
                producers[i] = (node["index"], port)
    known = set(graph["inputs"])
    known.update(
        t.record["index"]
        for t in tensors
        if t.record.get("section") or t.record["kind"] in (4, 5, "const_tensor") or t.record.get("storage_binding")
    )
    unresolved = set()
    for node in graph["nodes"]:
        for port, i in enumerate(node["inputs"]):
            if not valid(i):
                continue
            if i in producers:
                src, out = producers[i]
                graph["edges"].append(
                    {"producer": src, "output": out, "tensor": i, "consumer": node["index"], "input": port}
                )
            elif i not in known:
                unresolved.add(i)
    graph["unresolved"] = sorted(unresolved)
    errors.extend(f"missing producer for tensor {i}" for i in graph["unresolved"])
    return graph


def _outer(graph, tensors):
    nodes = []
    result = {"nodes": nodes, "inputs": [], "outputs": [], "errors": [], "edges": [], "subgraphs": []}
    keys = {}

    def bind(index, direction, port, tensor):
        if index >= len(nodes) or direction not in ("input", "output"):
            raise Bad("Invalid RKNN JSON connection")
        node = nodes[index]
        if port >= node["attributes"].get(direction + "_num", 65536):
            raise Bad("RKNN port outside node")
        slots = node[direction + "s"]
        if port in slots and slots[port] != tensor:
            raise Bad("Conflicting RKNN JSON ports")
        slots[port] = tensor

    for i, n in enumerate(_records(graph, "nodes")):
        for key in ("input_num", "output_num"):
            if key in n:
                _id(n[key])
        nodes.append(
            {"index": i, "name": n.get("name"), "op_type": n.get("op"), "inputs": {}, "outputs": {}, "attributes": n}
        )
    for tensor in tensors:
        t = tensor.record
        key = (t["kind"], t["tensor_id"])
        if t["kind"] == "virtual_tensor":
            key = (t["node_id"], t["output_port"])
            bind(key[0], "output", key[1], t["index"])
        if key in keys:
            raise Bad("Duplicate RKNN JSON tensor")
        keys[key] = t["index"]

    def lookup(kind, index):
        if type(kind) not in (str, int) or (kind, _id(index)) not in keys:
            raise Bad("Unknown RKNN JSON tensor")
        return keys[kind, index]

    for edge in _records(graph, "connection"):
        right = edge.get("right_node")
        if isinstance(right, dict):
            i = lookup(_id(right.get("node_id")), right.get("tensor_id"))
        else:
            right = edge.get("right_tensor")
            if not isinstance(right, dict):
                raise Bad("Missing RKNN JSON connection target")
            i = lookup(right.get("type"), right.get("tensor_id"))
        bind(_id(edge.get("node_id")), edge.get("left"), _id(edge.get("left_tensor_id")), i)
    ports = {"input": {}, "output": {}}
    for item in _records(graph, "graph"):
        side = item.get("left")
        if side not in ("input", "output"):
            raise Bad("Invalid RKNN graph direction")
        port = _id(item.get("left_tensor_id"))
        if port in ports[side]:
            raise Bad("Duplicate RKNN graph port")
        ports[side][port] = lookup(item.get("right"), item.get("right_tensor_id"))
    for side, mapping in ports.items():
        for owner in [result, *nodes]:
            slots = mapping if owner is result else owner[side + "s"]
            if slots and max(slots) >= len(slots):
                raise Bad("Sparse RKNN JSON ports")
            owner[side + "s"] = [slots[i] for i in range(len(slots))]
    for owner, original in [(result, graph), *zip(nodes, graph.get("nodes", []))]:
        for side in ("input", "output"):
            count = original.get(side + "_num")
            if count is not None and count != len(owner[side + "s"]):
                result["errors"].append(f"Declared {side} count disagrees with connections")
    return _edges(result, tensors)


# See the RV1106 task table in FORMAT-rknn.md.
TASK_FIELDS = (
    "flags",
    "operator_index",
    "enable_mask",
    "interrupt_mask",
    "interrupt_clear",
    "interrupt_status",
    "register_count",
    "register_offset",
)


def _task_descriptor(task, old):
    words = task["words"]
    order = (4, 5, 6, 7, 8, 9, 0, 1) if old else range(8)
    result = {field: words[index] for field, index in zip(TASK_FIELDS, order)}
    result.update({key: task[key] for key in ("offset", "length", "words")})
    return result


CNA_REGISTERS = {
    0x1014: "stride_dilation",
    0x1028: "output_width",
    0x102C: "output_pixel_count",
    0x1038: "kernel_shape_channels",
    0x1068: "leading_padding",
    0x1030: "weight_byte_count",
    0x1110: "weight_base_address",
}

# Address-register roles confirmed by the relocation and task controls in FORMAT-rknn.md.
BUFFER_ACCESS = {
    (0x1070, 0x0201): "read",
    (0x1088, 0x0201): "read",
    (0x1110, 0x0201): "read",
    (0x4018, 0x1001): "write",
    (0x4020, 0x1001): "write",
    (0x5018, 0x2001): "read",
    (0x5020, 0x2001): "read",
    (0x5038, 0x2001): "read",
}


def command_bindings(window, rows, base, tasks, tensors):
    """Join serialized tensor names and command indices to bounded task data."""
    names = {}
    for tensor in tensors:
        name = tensor.record["name"]
        names[name] = tensor.record["index"] if name not in names else None
    by_offset = {}
    for i, task in enumerate(tasks):
        if task["length"]:
            by_offset.setdefault(task["offset"], []).append(i)
    starts = sorted(by_offset)
    bindings = {}
    seen_commands = set()
    associations = 0
    for row in rows:
        tensor = names.get(row["name"])
        if tensor is None or tensor in bindings:
            return None
        references = []
        for displacement, index in row["references"]:
            offset = base + index * COMMAND_WORD.size
            span = bisect_right(starts, offset) - 1
            if span < 0 or offset in seen_commands:
                return None
            task_indices = by_offset[starts[span]]
            task = tasks[task_indices[0]]
            if offset + COMMAND_WORD.size > task["offset"] + task["length"]:
                return None
            associations += len(task_indices)
            if associations > MAX_COMMAND_REFERENCES:
                return None
            raw = window.read(window.start + offset, COMMAND_WORD.size)
            if len(raw) != COMMAND_WORD.size:
                raise pparse.EndOfDataException("Truncated RKNN register command binding")
            register, value, tag = COMMAND_WORD.unpack(raw)
            references.append(
                {
                    "task_indices": task_indices.copy(),
                    "command_index": index,
                    "command_offset": offset,
                    "tensor_offset": displacement,
                    "register": register,
                    "value": value,
                    "tag": tag,
                    "access": BUFFER_ACCESS.get((register, tag)),
                }
            )
            seen_commands.add(offset)
        bindings[tensor] = references
    return [{"tensor": tensor, "references": refs} for tensor, refs in sorted(bindings.items())]


def rv_reshape_bypasses(graph, tensors, tasks, bindings):
    """Find the confirmed single-task Reshape route around an auxiliary input."""
    by_operator = {}
    for index, task in enumerate(tasks):
        by_operator.setdefault(task["operator_index"], []).append(index)

    unresolved = set(graph["unresolved"])
    bound_tensors = {row["tensor"] for row in bindings}
    candidates = {}
    for op in graph["nodes"]:
        inputs, outputs = op["inputs"], op["outputs"]
        indices = by_operator.get(op["index"], [])
        if op["op_type"] != "Reshape" or len(inputs) != 3 or len(outputs) != 1 or len(indices) != 1:
            continue
        if any(not 0 <= tensor < len(tensors) for tensor in inputs + outputs):
            continue
        primary, _, auxiliary = inputs
        source, shape_tensor, extra = (tensors[index].record for index in inputs)
        if (
            primary not in unresolved
            and auxiliary in unresolved
            and auxiliary not in bound_tensors
            and outputs[0] != primary
            and source["name"]
            and extra["name"] == source["name"] + "_exSecondary"
            and extra["kind"] == 3
            and shape_tensor["kind"] in (4, 5)
        ):
            candidates[indices[0]] = (op["index"], primary, auxiliary, outputs[0])
    if not candidates:
        return []

    by_task = {task: {} for task in candidates}
    for row in bindings:
        for ref in row["references"]:
            for task in ref["task_indices"]:
                if task in by_task:
                    key = (row["tensor"], ref["register"], ref["tag"], ref["tensor_offset"])
                    by_task[task].setdefault(key, []).append(ref["command_offset"])

    bypasses = []
    for task, (op, source, auxiliary, output) in candidates.items():
        refs = by_task[task]
        reads = refs.get((source, 0x5018, 0x2001, 0), [])
        writes = refs.get((output, 0x4020, 0x1001, 0), [])
        if len(refs) == 2 and len(reads) == len(writes) == 1:
            bypasses.append(
                {
                    "operator": op,
                    "tensor": auxiliary,
                    "task": task,
                    "source_tensor": source,
                    "output_tensor": output,
                    "source_read_offset": reads[0],
                    "output_write_offset": writes[0],
                }
            )
    return bypasses


def _rv_tensors(rv):
    storage = {record["index"]: record for record in rv["weights"]}
    tensors = []
    for i, item in enumerate(_records(rv["metadata"], "subgraph_tensors")):
        span = storage.get(i)
        record = {
            "index": i,
            "name": item.get("name", ""),
            "shape": item.get("orig_shape") or [],
            "physical_shape": item.get("shape") or [],
            "kind": "const_tensor" if item.get("category") == "WEIGHT" else item.get("category"),
            "layout": item.get("layout"),
            "type": LEGACY.get(item.get("dtype")),
            "quantization": item.get("quantinfo"),
        }
        for shape in (record["shape"], record["physical_shape"]):
            if (
                not isinstance(shape, list)
                or len(shape) > 64
                or any(type(dim) is not int or not 0 <= dim <= 0xFFFFFFFF for dim in shape)
            ):
                raise Bad("Invalid RKNN tensor dimensions")
        tensors.append(_storage(record, span, span.get("data") if span else None))
    return tensors


def _rv_graph(metadata, tensors):
    graph = {"index": 0, "nodes": [], "edges": [], "errors": [], "inputs": [], "outputs": []}
    for i, row in enumerate(_records(metadata, "operators")):
        inputs = row.get("inputs") or []
        outputs = row.get("outputs") or []
        if any(not isinstance(refs, list) or any(type(j) is not int for j in refs) for refs in (inputs, outputs)):
            raise Bad("Invalid RKNN operator edges")
        if row.get("type") == "InputOperator":
            graph["inputs"].extend(j for j in outputs if 0 <= j < len(tensors) and tensors[j].record["kind"] == "INPUT")
        if row.get("type") == "OutputOperator":
            graph["outputs"].extend(
                j for j in inputs if 0 <= j < len(tensors) and tensors[j].record["kind"] == "OUTPUT"
            )
        graph["nodes"].append(
            {
                "index": i,
                "name": row.get("name"),
                "op_type": row.get("type"),
                "inputs": inputs,
                "outputs": outputs,
                "attributes": row.get("params"),
                "taskinfo": row.get("taskinfo"),
            }
        )
    return _edges(graph, tensors)


def conv_register_attributes(stride, kernel, padding):
    attrs = {}
    if len(stride) == 1:
        (config,) = stride
        y, x = (config >> 3) & 7, config & 7
        # Plain CNA Conv allows two five-bit dilation fields.
        if config & ~0x03FF003F == 0 and y and x:
            attrs["strides"] = [y, x]
            attrs["dilations"] = [1 + ((config >> 21) & 31), 1 + ((config >> 16) & 31)]
    if len(kernel) == 1:
        (config,) = kernel
        y, x = (config >> 16) & 255, config >> 24
        if y and x:
            attrs["kernel_shape"] = [y, x]
    if len(padding) == 1:
        (config,) = padding
        if config <= 0xFFFF:
            attrs["pad_top"] = config & 255
            attrs["pad_left"] = config >> 8
    return attrs


def find_auxiliary_transfer(tasks, inputs, address):
    """Find an unambiguous base-address write, followed by a local read."""
    reaching = {base: (indices[0], None, None, None, None) for base, indices in inputs.items() if len(indices) == 1}
    for task_index, reads, writes in tasks:
        if not reads:
            for destination, _ in writes:
                reaching.pop(destination, None)
            continue
        for source, read_offset in reads:
            if source == address and source in reaching:
                tensor, first_task, first_read, producer, producer_write = reaching[source]
                if producer is not None:
                    return {
                        "source_tensor": tensor,
                        "source_read_task": first_task,
                        "producer_task": producer,
                        "consumer_task": task_index,
                        "source_read_offset": first_read,
                        "write_offset": producer_write,
                        "consumer_read_offset": read_offset,
                    }
        sources = []
        for source, read_offset in reads:
            if source in reaching:
                tensor, first_task, first_read, _, _ = reaching[source]
                sources.append(
                    (
                        tensor,
                        first_task if first_task is not None else task_index,
                        first_read if first_read is not None else read_offset,
                    )
                )
        for destination, _ in writes:
            reaching.pop(destination, None)
        if len(writes) == 1 and len(sources) == len(reads) and len({item[0] for item in sources}) == 1:
            ((destination, write_offset),) = writes
            tensor, first_task, first_read = min(sources, key=lambda item: (item[1], item[2]))
            reaching[destination] = tensor, first_task, first_read, task_index, write_offset
    return None


class Rknn(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "rknn"
    DEFAULT_NAME = "unnamed.rknn"

    def metadata(self):
        return self.root_node().value["metadata"]

    def coverage(self):
        value = self.root_node().value
        size = value["size"]
        unknown = end = 0
        for region in sorted(value["regions"], key=lambda r: r["offset"]):
            if region["kind"] == "embedded":
                continue
            start = region["offset"]
            stop = start + region["length"]
            unknown += max(0, stop - max(start, end))
            end = max(stop, end)
        return {
            "size": size,
            "known": size - unknown,
            "percent": 100 * (size - unknown) / size,
            "regions": value["regions"],
        }

    def _model(self):
        model = self.root_node().value.get("model")
        return model.value["root_table"].value if model else {}

    def _task_records(self, graph):
        value = self.root_node().value
        if graph == 0 and "rv" in value:
            return value["rv"]["tasks"]
        return value.get("compiled_tasks", {}).get(str(graph), [])

    def tasks(self, graph=0):
        """Return graph-local tasks with extraction-relative command ranges."""
        old = "metadata" in self.root_node().value.get("rv", {})
        result = []
        for task in self._task_records(graph):
            if "words" in task:
                descriptor = _task_descriptor(task, old)
                if "descriptor_offset" in task:
                    descriptor["descriptor_offset"] = task["descriptor_offset"]
            else:
                descriptor = dict(task, register_count=task["length"] // LEGACY_WORD.size)
            result.append(descriptor)
        return result

    def commands(self, task_index, graph=0):
        """Yield stored register writes from one graph-local task."""
        task = self._task_records(graph)[task_index]
        legacy = "words" not in task
        rv = "rv" in self.root_node().value
        word = LEGACY_WORD if legacy else COMMAND_WORD
        window = SourceWindow(self._extraction)
        start = task["offset"]
        length = task["length"]
        for delta in range(0, length, 4096):
            size = min(length - delta, 4096)
            data = window.read(window.start + start + delta, size)
            if len(data) != size:
                raise pparse.EndOfDataException("Truncated RKNN register commands")
            for index, parts in enumerate(word.iter_unpack(data)):
                register, value, tag = (parts[1], parts[2], parts[0]) if legacy else parts
                yield {
                    "offset": start + delta + index * 8,
                    "register": register,
                    "value": value,
                    "tag": tag,
                    "name": CNA_REGISTERS.get(register) if rv and tag == 0x0201 else None,
                }

    def tensors(self, graph=0):
        """Graph-local tensor order. Select graph=None for the outer JSON graph."""
        value = self.root_node().value
        if graph == 0 and "metadata" in value.get("rv", {}):
            return _rv_tensors(value["rv"])
        fields = self._model()
        graphs = vector(fields, "graphs")
        if graph is None or not graphs:
            return _json_tensors(plain(value.get("graph", {})), value["constants"])
        sections = vector(fields, {1: "legacy_sections", 6: "sections"}.get(fields.get("version")))
        result = []
        storage = {}
        shared = value.get("shared_sections", {}).get(str(graph), {})
        for i, node in enumerate(vector(graphs[graph].value, "tensors")):
            t = node.value
            section = t.get("section", 0)
            record = {
                "index": i,
                "name": t.get("name", ""),
                "dtype": t.get("dtype", 0),
                "type": DTYPES.get(t.get("dtype")),
                "shape": list(vector(t, "shape")),
                "physical_shape": list(vector(t, "physical_shape")),
                "kind": t.get("kind", 0),
                "layout": t.get("layout", 0),
                "declared_size": t.get("declared_size", 0),
                "section": section,
                "quantization": _quant(t),
            }
            span = data = None
            if section and section < len(sections):
                span = value["sections"][section]
                data = sections[section].value.get("data")
                if alias := shared.get(str(i)):
                    record["storage_alias"] = alias.copy()
                    record["stored_offset"] = span["offset"]
                    record["stored_nbytes"] = span["length"]
                    span = value["sections"][alias["section"]]
                    data = sections[alias["section"]].value["data"]
                elif span and span["length"]:
                    alias = storage.setdefault((span["offset"], span["length"]), i)
                    if alias != i:
                        record["alias_of"] = alias
            elif rv_span := value.get("rv", {}).get("flat_weights", {}).get(str(i)):
                span, data = rv_span, rv_span["data"]
                if "storage_binding" in rv_span:
                    record["storage_binding"] = rv_span["storage_binding"].copy()
            result.append(_storage(record, span, data))
        return result

    def _annotate_rv_graph(self, graph, tensors):
        """Corroborate task data using the feature arena in a single RV1106 graph."""
        tasks = self.tasks()
        if not tasks or any(task["operator_index"] >= len(graph["nodes"]) for task in tasks):
            return
        # Graph inspection uses a bounded command prefix. commands() can read the complete stream.
        if sum(task["length"] for task in tasks) > 4 << 20:
            return
        by_operator = {}
        output_writes = {}
        transfers = {}
        registers = {}
        for task_index, task in enumerate(tasks):
            operator = task["operator_index"]
            by_operator.setdefault(operator, []).append(task_index)
            reads, writes = set(), set()
            for command in self.commands(task_index):
                reg, tag, value = command["register"], command["tag"], command["value"]
                geometry = tag == 0x0201 and reg in (0x1014, 0x1038, 0x1068, 0x1070)
                if (geometry or (reg, tag) == (0x4020, 0x1001)) and (value or reg == 0x1068):
                    registers.setdefault((operator, reg), set()).add(value)
                if (reg, tag) == (0x5018, 0x2001) and value:
                    reads.add((value, command["offset"]))
                if (reg, tag) == (0x5038, 0x2001) and value:
                    reads.add((value, command["offset"]))

                if (reg, tag) == (0x4020, 0x1001) and value:
                    write = (value, command["offset"])
                    writes.add(write)
                    output_writes[(operator, value)] = (task_index, command["offset"])
            transfers.setdefault(operator, []).append((task_index, sorted(reads), sorted(writes)))

        first = next((n for n in graph["nodes"] if n["op_type"] != "InputOperator"), None)
        if first is None or first["op_type"] != "Conv" or not first["inputs"] or len(first["outputs"]) != 1:
            return
        src, dst = first["inputs"][0], first["outputs"][0]
        if not (0 <= src < len(tensors) and 0 <= dst < len(tensors)):
            return
        if tensors[src].value.get("kind") != 1 or tensors[dst].value.get("kind") not in (2, 3):
            return
        sources = registers.get((first["index"], 0x1070), set())
        destinations = registers.get((first["index"], 0x4020), set())
        if len(sources) != 1 or len(destinations) != 1:
            return
        arena = next(iter(sources)) - tensors[src].value.get("storage_relative", 0)
        if arena < 0 or arena != next(iter(destinations)) - tensors[dst].value.get("storage_relative", 0):
            return

        unresolved = set(graph["unresolved"])
        graph["auxiliary_writes"] = []
        auxiliary_transfers = []
        for op in graph["nodes"]:
            index = op["index"]
            if index in by_operator:
                op["task_indices"] = by_operator[index]
            if op["op_type"] == "Conv":
                attrs = conv_register_attributes(
                    registers.get((index, 0x1014), set()),
                    registers.get((index, 0x1038), set()),
                    registers.get((index, 0x1068), set()),
                )
                if attrs:
                    op["command_attributes"] = attrs
            available_inputs = {}
            for tensor in set(op["inputs"]) - unresolved:
                if 0 <= tensor < len(tensors) and tensors[tensor].value.get("kind") in (1, 2, 3):
                    address = arena + tensors[tensor].value.get("storage_relative", 0)
                    available_inputs.setdefault(address, []).append(tensor)
            targets = {}
            for tensor in sorted(set(op["inputs"]) & unresolved):
                if not 0 <= tensor < len(tensors):
                    continue
                record = tensors[tensor].value
                if record.get("kind") == 3 and "_exSecondary" in record.get("name", ""):
                    targets[tensor] = arena + record.get("storage_relative", 0)
            occurrences = Counter(targets.values())
            task_ids = by_operator.get(index, [])
            contiguous = task_ids and task_ids[-1] - task_ids[0] + 1 == len(task_ids)
            for tensor, address in targets.items():
                if address != arena and (write := output_writes.get((index, address))):
                    graph["auxiliary_writes"].append(
                        {"operator": index, "tensor": tensor, "task": write[0], "command_offset": write[1]}
                    )
                if (
                    contiguous
                    and occurrences[address] == 1
                    and op["op_type"] in ("OutputOperator", "Transpose", "Reshape", "exSoftmax13")
                ):
                    transfer = find_auxiliary_transfer(transfers.get(index, []), available_inputs, address)
                    if transfer is not None:
                        transfer.update(operator=index, tensor=tensor)
                        auxiliary_transfers.append(transfer)
        if auxiliary_transfers:
            graph["auxiliary_transfers"] = auxiliary_transfers

    def graph(self):
        value = self.root_node().value
        outer = _outer(plain(value.get("graph", {})), self.tensors(None))
        if "metadata" in value.get("rv", {}):
            outer["subgraphs"].append(_rv_graph(value["rv"]["metadata"], self.tensors()))
        window = SourceWindow(self._extraction)
        base = window.start
        compiled_graphs = vector(self._model(), "graphs")
        for index, graph in enumerate(compiled_graphs):
            fields = graph.value
            inner = {
                "index": index,
                "nodes": [],
                "edges": [],
                "errors": [],
                "inputs": list(vector(fields, "inputs")),
                "outputs": list(vector(fields, "outputs")),
            }
            for i, node in enumerate(vector(fields, "nodes")):
                f = node.value
                ctx = node.ctx()
                offsets = sorted((off, k) for k, off in ctx._field_offsets.items() if off)
                attrs = {}
                for j, (off, k) in enumerate(offsets):
                    if k not in (1, 2, 4, 5):
                        stop = offsets[j + 1][0] if j + 1 < len(offsets) else ctx._table_size
                        attrs[f"slot_{k}"] = {"offset": node.tell() - base + off, "length": stop - off}
                attrs.update(value.get("operator_parameters", {}).get(str(node.tell() - base), {}))
                inner["nodes"].append(
                    {
                        "index": i,
                        "name": f.get("name", ""),
                        "op_type": f.get("op_type", ""),
                        "inputs": list(vector(f, "inputs")),
                        "outputs": list(vector(f, "outputs")),
                        "attributes": attrs,
                    }
                )
            tensors = self.tensors(index)
            _edges(inner, tensors)
            rv = value.get("rv")
            if rv is not None and "metadata" not in rv and len(compiled_graphs) == 1:
                self._annotate_rv_graph(inner, vector(fields, "tensors"))
            tasks = self.tasks(index)
            if rv is None:
                for task_index, task in enumerate(tasks):
                    inner["nodes"][task["operator_index"]].setdefault("task_indices", []).append(task_index)
            if tasks and (refs := value.get("command_references", {}).get(str(graph.tell() - base))) is not None:
                offset = rv["command_offset"] if rv else value.get("command_offsets", {}).get(str(index))
                if offset is not None:
                    bindings = command_bindings(window, refs, offset, tasks, tensors)
                    if bindings is not None:
                        inner["command_bindings"] = bindings
                        if rv and len(compiled_graphs) == 1:
                            bypasses = rv_reshape_bypasses(inner, tensors, tasks, bindings)
                            if bypasses:
                                inner["auxiliary_bypasses"] = bypasses
            outer["subgraphs"].append(inner)
        return outer
