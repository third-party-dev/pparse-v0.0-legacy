"""Progressive envelope and bounded RKNN schema traversal (FORMAT-rknn.md)."""

import base64
import binascii
import json
import math
import re
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import configure_pparser as flatbuffers
from thirdparty.pparse.lazy.json import configure_pparser as json_parser
from thirdparty.pparse.lib.derive import SourceWindow

from .attributes import OPS_WITH_ATTRIBUTES, operator_attributes
from .command_layout import MAX_COMMAND_REFERENCES, TASK_WORDS, reference_vector, v1_tasks, v6_task_sections, v6_tasks

VERSIONS = (1, 2, 6, 0x1003, 0x1004)
MAX_JSON = 4 << 20
MAX_OFFSET = (1 << 63) - 1
Bad = pparse.UnsupportedFormatException


def header_size(version, length, head):
    # The Toolkit 1.3 custom export uses the v1 prefix despite version 2.
    if version == 1 or (
        version == 2 and not length and head[32:33] == b"{" and 0 < int.from_bytes(head[24:32], "little") <= MAX_JSON
    ):
        return 24
    return 64


def region(value, name, start, length, evidence, kind="opaque"):
    if length != 0:
        value["regions"].append({"kind": kind, "name": name, "offset": start, "length": length, "evidence": evidence})


def window(node):
    return SourceWindow(node.ctx().parser().source())


def extent(node, offset, length):
    w = window(node)
    if min(offset, length) < 0 or offset + length > MAX_OFFSET - w.start:
        raise Bad("Impossible RKNN extent")
    if length and not w.read(w.start + offset + length - 1, 1):
        raise node.ctx().not_enough(length, 0, "RKNN region")
    return pparse.Range(w.data.open(w.start + offset), length)


def child(node, name, start, length):
    source = node.ctx().parser().source()
    return pparse.BytesExtraction.child_of(source, f"{source.name()}/{name}", extent(node, start, length))


class RknnState(pparse.State):
    """RKNN state family."""


class Complete(RknnState, pparse.CompleteState):
    """Terminal state."""


class Data(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "RKNN constant")
        ctx._next_state(Complete)
        return pparse.ASCEND


class Header(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        head = ctx.peek_exact(8, "RKNN signature")
        value = node._value
        value.update(metadata={}, regions=[], constants=[])
        if head == b"CYPTRKNN":
            value["metadata"]["encrypted"] = True
            ctx.skip(8)
            ctx._next_state(Finish)
        elif head.startswith(b"RKNN"):
            version, length = ctx.peek_unpack("<QQQ", "RKNN header")[1:]
            if version == 2 and not length:
                head = ctx.peek_exact(33, "RKNN v2 header")
            h = header_size(version, length, head)
            value["metadata"]["version"] = version
            value.update(header_size=h, payload_size=length)
            region(value, "reserved", 4, 4, "uninterpreted prefix word")
            ctx.skip(24)
            ctx._next_state(Payload if version in VERSIONS else Finish)
        elif head[4:] == b"RKNN":
            length = window(node).remaining(node.tell())
            if length is None:
                raise pparse.EndOfDataException("Bare RKNN length pending")
            value.update(header_size=0, payload_size=length)
            ctx._next_state(Payload)
        else:
            raise Bad("Invalid RKNN signature")
        return pparse.AGAIN


class Payload(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        h, n = value["header_size"], value["payload_size"]
        version = value["metadata"].get("version")
        w = window(node)
        extent(node, h, n)
        identified = version in (None, 2, 6) and n >= 8 and w.read(w.start + h + 4, 4) == b"RKNN"
        if h == 64:
            ctx.peek_exact(40, "RKNN extended header")
            region(value, "header extension", 24, 40, "unknown version-specific fields")
        ctx.seek(w.start + h + n)
        if identified:
            start_model(node, h, n, "schema")
        elif version in (0x1003, 0x1004):
            ctx._next_state(RvHeader)
        else:
            if version != 1:
                region(value, "compiled payload", h, n, "unsupported RKNN payload layout")
            ctx._next_state(JsonBlock)
        return pparse.AGAIN


def start_model(node, offset, length, schema):
    source = child(node, "model.flatbuffers", offset, length)
    parser = flatbuffers(
        pkg_namespace="thirdparty.pparse.data",
        relative_path=f"fbs/rknn/{schema}.json",
        defer_bytes=0,
        required_children=True,
    )(source, "rknn_model")
    value = node._value
    value["model"] = parser.new_result_root(parent=node)
    value["model_span"] = [offset, length]
    # One pending vector cursor per level. Schema is acyclic.
    value["check"] = {
        "work": [[offset, 1, "rknn.Root"]],
        "spans": [[offset, offset + 8]],
        "tables": 0,
        "items": 0,
        "slots": 0,
        "strings": 0,
        "lengths": {},
        "command_items": 0,
    }
    node.ctx()._next_state(CheckTable)


def align64(size):
    return (size + 63) & ~63


class RvHeader(RknnState):
    """Locate metadata, task descriptors and the command block in RV1106 packages."""

    def parse_data(self, node):
        value = node._value
        ctx = node.ctx()
        h = value["header_size"]
        end = h + value["payload_size"]
        w = window(node)
        old = value["metadata"]["version"] == 0x1003
        head = w.read(w.start + h, min(16, end - h))
        if len(head) == 16:
            length, table_size, count, command_size = struct.unpack("<4I", head)
            metadata = h + 64 if old else end - length
            table = align64(metadata + length - h) + h if old else h + 64
            commands = table + table_size
            command_end = commands + command_size
            upper = end if old else metadata
            if (
                0 < count <= 50000
                and table_size == align64(count * 40)
                and command_size > 0
                and command_size % 8 == 0
                and 8 <= length <= end - h - 64
                and command_end <= upper
                and (old or w.read(w.start + metadata + 4, 4) == b"RKNN")
            ):
                known = [[h, h + 16]]
                rv = {
                    "metadata_offset": metadata,
                    "metadata_length": length,
                    "task_offset": table,
                    "task_count": count,
                    "command_offset": commands,
                    "command_length": command_size,
                    "tasks": [],
                    "known": known,
                }
                if not old or self.read_json(w, rv):
                    value["rv"] = rv
                    ctx._next_state(RvTask)
                    return pparse.AGAIN
        region(value, "compiled payload", h, end - h, "unrecognized RV1106 framing")
        ctx._next_state(JsonBlock)
        return pparse.AGAIN

    @staticmethod
    def read_json(w, rv):
        offset, size = rv["metadata_offset"], rv["metadata_length"]
        if size > MAX_JSON or size % 4:
            return False
        try:
            decoded = base64.b64decode(w.read(w.start + offset, size), validate=True)
            metadata = json.loads(decoded)
            # Bound recursive conversion and XML serialization of this input.
            if not isinstance(metadata, dict) or metadata.get("model_version") != 0x1003:
                return False
            pending = [(metadata, 0)]
            while pending:
                item, depth = pending.pop()
                if depth > 32 or (isinstance(item, float) and not math.isfinite(item)):
                    return False
                if isinstance(item, dict):
                    pending.extend((entry, depth + 1) for entry in item.values())
                elif isinstance(item, list):
                    pending.extend((entry, depth + 1) for entry in item)
        except (ValueError, binascii.Error, RecursionError):
            return False
        rows = metadata.get("subgraph_tensors")
        if not isinstance(rows, list) or len(rows) != metadata.get("subgraph_tensor_num") or len(rows) > 50000:
            return False
        rv["metadata"] = metadata
        rv["known"].append([offset, offset + size])
        return True


class RvTask(RknnState):
    def parse_data(self, node):
        value = node._value
        rv = value["rv"]
        ctx = node.ctx()
        w = window(node)
        index = len(rv["tasks"])
        old = "metadata" in rv
        if index == rv["task_count"]:
            if old:
                value["metadata"]["inner"] = {
                    name: rv["metadata"][name]
                    for name in ("target", "target_platform", "toolkit_version", "framework_name")
                    if name in rv["metadata"]
                }
                rv["weights"] = []
                ctx._next_state(RvWeight)
            else:
                start_model(node, rv["metadata_offset"], rv["metadata_length"], "rv1106")
            return pparse.AGAIN
        offset = rv["task_offset"] + 40 * index
        raw = w.read(w.start + offset, 40)
        if len(raw) != 40:
            raise ctx.not_enough(40, len(raw), "RKNN task")
        words = list(struct.unpack("<10I", raw))
        field = 0 if old else 6
        # The file uses a block-relative displacement in the ABI address field.
        count = words[field]
        relative = words[field + 2] | (words[field + 3] << 32)
        length = 8 * count
        if relative % 8 or relative + length > rv["command_length"]:
            raise Bad("RKNN task commands outside command block")
        start = rv["command_offset"] + relative
        if index:
            prev = rv["tasks"][-1]
            if prev["offset"] + prev["length"] > start:
                raise Bad("Unordered or overlapping RKNN task commands")
        data = ctx.parser().new_node(node, state=Data, reader=extent(node, start, length))
        rv["tasks"].append({"words": words, "offset": start, "length": length, "data": data})
        rv["known"].append([offset, offset + 40])
        rv["known"].append([start, start + length])
        return pparse.AGAIN


class RvWeight(RknnState):
    """Attach data only where the physical size fits the next stored weight."""

    def parse_data(self, node):
        value = node._value
        rv = value["rv"]
        ctx = node.ctx()
        base = rv["command_offset"] + rv["command_length"]
        limit = value["header_size"] + value["payload_size"] - base
        if "pending_weights" not in rv:
            rows = rv["metadata"]["subgraph_tensors"]
            rv["pending_weights"] = sorted(
                [row["offset"], index]
                for index, row in enumerate(rows)
                if isinstance(row, dict)
                and row.get("category") == "WEIGHT"
                and type(row.get("offset")) is int
                and 0 <= row["offset"] < limit
            )
        pending = rv["pending_weights"]
        index = len(rv["weights"])
        if index == len(pending):
            rv.pop("pending_weights")
            gaps(value, rv.pop("known"), "compiled payload gap")
            ctx._next_state(JsonBlock)
            return pparse.AGAIN
        offset, tensor = pending[index]
        row = rv["metadata"]["subgraph_tensors"][tensor]
        shape = row.get("shape")
        dtype = row.get("dtype")
        width = 1 if dtype == "INT8" else 4 if dtype == "INT32" else 0
        stop = pending[index + 1][0] if index + 1 < len(pending) else limit
        span = {"index": tensor, "offset": base + offset, "length": None}
        if (
            width
            and isinstance(shape, list)
            and 0 < len(shape) <= 16
            and all(type(dim) is int and 0 < dim <= limit for dim in shape)
        ):
            size = math.prod(shape) * width
            shared_offset = index > 0 and pending[index - 1][0] == offset
            if not shared_offset and size <= stop - offset:
                span["length"] = size
                span["data"] = ctx.parser().new_node(node, state=Data, reader=extent(node, base + offset, size))
                rv["known"].append([base + offset, base + offset + size])
        rv["weights"].append(span)
        return pparse.AGAIN


class CheckTable(RknnState):
    """Bound amplification by repeated references before the generic reader creates nodes."""

    def parse_data(self, node):
        value = node._value
        check = value["check"]
        work = check["work"]
        ctx = node.ctx()
        h, length = value["model_span"]
        end = h + length
        if not work:
            ctx.queue(value["model"], required=True)
            ctx._next_state(Model)
            return pparse.AGAIN
        w = window(node)
        schema = value["model"].ctx().parser().schema

        def read_bytes(p, size):
            if p < h or p + size > end:
                raise Bad("RKNN field outside FlatBuffer")
            data = w.read(w.start + p, size)
            if len(data) != size:
                raise ctx.not_enough(size, len(data), "RKNN field")
            return data

        def read(p, fmt):
            return struct.unpack("<" + fmt, read_bytes(p, struct.calcsize("<" + fmt)))[0]

        def target(p):
            delta = read(p, "I")
            if delta < 4:
                raise Bad("Invalid RKNN forward reference")
            return p + delta

        p, left, name = work[-1]
        if name == "string":
            start = target(p)
            # The end of the offset vector precedes its strings.
            if start < p + 4 * left:
                raise Bad("RKNN string overlaps offset vector")
            length = read(start, "I")
            end_string = start + 5 + length
            if check["strings"] + length > 16 << 20 or read(end_string - 1, "B"):
                raise Bad("Invalid RKNN string vector entry")
            check["strings"] += length
            check["spans"].append([start, end_string])
            work.pop()
            if left > 1:
                work.append([p + 4, left - 1, name])
            return pparse.AGAIN
        t = target(p)
        v = t - read(t, "i")
        n, m = read(v, "H"), read(v + 2, "H")
        if (
            t < h + 8
            or (t - h) % 4
            or v < h + 8
            or not 4 <= n <= 256
            or n % 2
            or m < 4
            or max(t + m, v + n) > end
            or (v < t + m and t < v + n)
        ):
            raise Bad("Invalid RKNN table or vtable")
        if name == "rknn.Root":
            off = read(v + 4, "H") if n >= 6 else 0
            if off and not 4 <= off <= m - 4:
                raise Bad("Invalid RKNN inner version field")
            version = read(t + off, "I") if off else 0
            if version not in (1, 6):
                value["metadata"]["inner"] = {"version": version}
                value.pop("check")
                value.pop("model")
                if "rv" in value:
                    gaps(value, value["rv"].pop("known"), "compiled payload gap")
                else:
                    region(value, "unknown model", h, end - h, "unsupported inner version")
                ctx._next_state(JsonBlock if h else Finish)
                return pparse.AGAIN
            check["version"] = version
        spans = [[v, v + n], [t, t + 4]]
        pending = []
        items = strings = 0
        op_type = None
        command_slot = command_key = None
        if name == "rknn.Node" and check.get("version") == 1:
            command_slot, command_key = 6, "legacy_command_references"
        elif name == "rknn.Graph" and check.get("version") == 6:
            command_slot, command_key = (5 if "rv" in value else 7), "command_references"
        fields = {f.get("id", 0): f for f in schema.objects[name]["fields"]}
        for i in range((n - 4) // 2):
            off = read(v + 4 + 2 * i, "H")
            if not off:
                continue
            f = fields.get(i)
            if not 4 <= off < m:
                raise Bad("RKNN slot outside table")
            if not f:
                if i == command_slot and off + 4 <= m:
                    refs, known = self.command_references(
                        check, read, read_bytes, t + off, t + m, command_key == "legacy_command_references"
                    )
                    if refs is not None:
                        value.setdefault(command_key, {})[str(t)] = refs
                        spans.extend(known)
                elif i == 8 and off + 4 <= m and op_type in OPS_WITH_ATTRIBUTES:
                    try:
                        attrs, regions = operator_attributes(read, t + off, t + m, op_type)
                    except Bad:
                        pass  # Optional operator payloads may use a different schema.
                    else:
                        if attrs:
                            value.setdefault("operator_parameters", {})[str(t)] = attrs
                            spans.extend(regions)
                continue
            desc = f["type"]
            kind = desc["base_type"]
            width = 1 if kind == "UByte" else 4
            if f["name"].startswith("raw_"):
                continue
            if off + width > m:
                raise Bad("RKNN field crosses table boundary")
            pos = t + off
            spans.append([pos, pos + width])
            if kind not in ("String", "Vector"):
                continue
            q = target(pos)
            count = read(q, "I")
            stop = q + 4 + count * desc.get("element_size", 1) if kind == "Vector" else q + 5 + count
            if stop > end or q < t + m:
                raise Bad("RKNN vector outside payload or overlaps table")
            if kind == "String":
                if name == "rknn.Node" and f["name"] == "op_type" and count <= 16 and "rv" not in value:
                    op_type = w.read(w.start + q + 4, count)
                strings += count
                if read(stop - 1, "B"):
                    raise Bad("Unterminated RKNN string")
            elif desc["element"] == "UByte":
                check["lengths"][str(q)] = count
                stop = q + 4  # The data is accounted for separately.
            elif desc["element"] == "String":
                if count > 50000:
                    raise Bad("RKNN shared-name vector exceeds metadata budget")
                items += count
                if count:
                    pending.append([q + 4, count, "string"])
            elif desc["element"] == "Obj":
                if count:
                    pending.append([q + 4, count, schema.objects_by_index[desc["index"]]["name"]])
            else:
                if f["name"] in ("shape", "physical_shape", "dims") and count > 64:
                    raise Bad("Excessive RKNN rank")
                items += count
            spans.append([q, stop])
        check["slots"] += (n - 4) // 2
        if check["slots"] > 250000:
            raise Bad("RKNN table slot budget exceeded")
        check["items"] += items
        check["tables"] += sum(count for _, count, name in pending if name != "string")
        check["strings"] += strings
        if check["tables"] > 50000 or check["items"] > 1000000 or check["strings"] > 16 << 20:
            raise Bad("RKNN metadata budget exceeded")
        check["spans"].extend(spans)
        work.pop()
        if left > 1:
            work.append([p + 4, left - 1, name])
        work.extend(pending)
        return pparse.AGAIN

    @staticmethod
    def command_references(check, read, read_bytes, field, table_end, legacy):
        charged = 0

        def charge(count):
            nonlocal charged
            charged += count
            if charged + check.get("command_items", 0) > MAX_COMMAND_REFERENCES:
                raise Bad("RKNN command references exceed metadata budget")

        try:
            refs, known = reference_vector(read, read_bytes, charge, field, table_end, legacy)
        except Bad:
            refs, known = None, []  # Optional fields from unrecognized layouts stay opaque.
        check["command_items"] = min(MAX_COMMAND_REFERENCES, check.get("command_items", 0) + charged)
        return refs, known


def vector(fields, key):
    return fields[key].value if key in fields else []


def gaps(value, spans, name):
    cursor = value["header_size"]
    for start, end in sorted(spans):
        if start > cursor:
            region(value, name, cursor, start - cursor, "outside verified fields")
        cursor = max(cursor, end)
    end = value["header_size"] + value["payload_size"]
    if cursor < end:
        region(value, name, cursor, end - cursor, "unparsed payload tail")


def rv_generated_weights(node, graph, tensors, normal_spans):
    """Find generated Softmax weights using the CNA read and metadata extent."""
    rv = node._value["rv"]
    candidates = {}
    base = rv["command_offset"] + rv["command_length"]
    limit = rv["metadata_offset"]
    for index, op in enumerate(vector(graph, "nodes")):
        fields = op.value
        inputs = vector(fields, "inputs")
        if fields.get("op_type") != "exSoftmax13" or len(inputs) != 3 or not 0 <= inputs[2] < len(tensors):
            continue
        tensor = tensors[inputs[2]].value
        if tensor.get("kind") != 8 or tensor.get("dtype") != 10 or not tensor.get("name", "").endswith("_rs_weight"):
            continue
        relative = tensor.get("storage_relative", 0)
        size = tensor.get("declared_size", 0)
        shape = vector(tensor, "physical_shape")
        start = base + relative
        if size and shape and math.prod(shape) * 2 == size and start + size <= limit:
            candidates[index] = (inputs[2], start, size)
    if not candidates:
        return {}
    tasks = [(i, task) for i, task in enumerate(rv["tasks"]) if task["words"][1] in candidates]
    if sum(task["length"] for _, task in tasks) > 4 << 20:
        return {}
    w = window(node)
    verified = {}
    for index, task in tasks:
        tensor, start, size = candidates[task["words"][1]]
        if tensor in verified:
            continue
        raw = w.read(w.start + task["offset"], task["length"])
        if len(raw) != task["length"]:
            raise node.ctx().not_enough(task["length"], len(raw), "RKNN Softmax task")
        for at, (register, val, tag) in enumerate(struct.iter_unpack("<HIH", raw)):
            if (register, tag, val) == (0x1110, 0x0201, start - rv["command_offset"]):
                verified[tensor] = (start, size, index, task["offset"] + at * 8)
                break

    spans = sorted(normal_spans + [(start, start + size, tensor) for tensor, (start, size, _, _) in verified.items()])
    if any(end > following for (_, end, _), (following, _, _) in zip(spans, spans[1:])):
        return {}
    return verified


def rv_flat_weights(node, fields):
    """Anchor the v4 arena to two independent first-Conv register writes."""
    rv = node._value["rv"]
    graphs = vector(fields, "graphs")
    if len(graphs) != 1 or not rv["tasks"]:
        return []
    graph = graphs[0].value
    tensors = vector(graph, "tensors")
    op = next((op.value for op in vector(graph, "nodes") if op.value.get("op_type") != "InputOperator"), {})
    inputs = vector(op, "inputs")
    if op.get("op_type") != "Conv" or len(inputs) != 3 or any(not 0 <= i < len(tensors) for i in inputs):
        return []
    weight, bias = (tensors[i].value for i in inputs[1:])
    if weight.get("kind") != 4 or bias.get("kind") != 4:
        return []
    first = rv["tasks"][0]
    if not 0 < first["length"] <= 8192:
        return []
    w = window(node)
    raw = w.read(w.start + first["offset"], first["length"])
    if len(raw) != first["length"]:
        raise node.ctx().not_enough(first["length"], len(raw), "RKNN first task")
    writes = {0x1110: set(), 0x5020: set()}
    for register, val, tag in struct.iter_unpack("<HIH", raw):
        if (register, tag) in ((0x1110, 0x0201), (0x5020, 0x2001)):
            writes[register].add(val)
    if any(len(values) != 1 for values in writes.values()):
        return []
    base = rv["command_offset"] + next(iter(writes[0x1110])) - weight.get("storage_relative", 0)
    if base != rv["command_offset"] + next(iter(writes[0x5020])) - bias.get("storage_relative", 0):
        return []
    if base < rv["command_offset"] + rv["command_length"]:
        return []
    limit = rv["metadata_offset"]
    spans = []
    for i, tensor in enumerate(tensors):
        row = tensor.value
        length = row.get("declared_size", 0)
        if row.get("kind") in (4, 5) and length:
            start = base + row.get("storage_relative", 0)
            if start + length > limit:
                return []
            spans.append((start, start + length, i))
    spans.sort()
    if any(end > following for (_, end, _), (following, _, _) in zip(spans, spans[1:])):
        return []
    generated = rv_generated_weights(node, graph, tensors, spans)
    spans.extend((start, start + size, i) for i, (start, size, _, _) in generated.items())
    # Keep the padding included in the declared physical storage span.
    for start, end, i in spans:
        data = node.ctx().parser().new_node(node, state=Data, reader=extent(node, start, end - start))
        entry = {"offset": start, "length": end - start, "data": data}
        if i in generated:
            _, _, task, command = generated[i]
            entry["storage_binding"] = {"task": task, "command_offset": command}
        rv.setdefault("flat_weights", {})[str(i)] = entry
    return [[start, end] for start, end, _ in spans]


def shared_sections(fields, sections):
    """Resolve declared shared names only where their file storage is unique."""
    shared = {name.value for name in vector(fields, "share_weights") if name.value}
    candidates = {name: [] for name in shared}
    if not shared:
        return {}
    for graph_index, graph in enumerate(vector(fields, "graphs")):
        for tensor_index, tensor in enumerate(vector(graph.value, "tensors")):
            row = tensor.value
            name = row.get("name")
            if name in candidates:
                candidates[name].append((graph_index, tensor_index, row))
    aliases = {}
    for matches in candidates.values():
        if len({g for g, _, _ in matches}) != len(matches):
            continue
        populated, empty = [], []
        for entry in matches:
            row = entry[2]
            section = row.get("section", 0)
            if row.get("kind") not in (4, 5) or not 0 < section < len(sections) or sections[section] is None:
                break
            (populated if sections[section]["length"] else empty).append(entry)
        else:
            if len(populated) != 1:
                continue
            source_graph, source_tensor, source = populated[0]
            source_length = sections[source["section"]]["length"]
            if source_length != source.get("declared_size"):
                continue
            source_metadata = weight_metadata(source)
            for graph_index, tensor_index, row in empty:
                if weight_metadata(row) == source_metadata:
                    aliases.setdefault(str(graph_index), {})[str(tensor_index)] = {
                        "graph": source_graph,
                        "tensor": source_tensor,
                        "section": source["section"],
                    }
    return aliases


def weight_metadata(row):
    return (
        tuple(row.get(key, 0) for key in ("dtype", "kind", "layout", "declared_size")),
        row.get("granularity", ""),
        row.get("quant_type", ""),
        tuple(tuple(vector(row, key)) for key in ("shape", "physical_shape", "low", "high", "scale", "zero_point")),
    )


def map_compiled_tasks(node, version, graphs, sections, used, spans):
    """Map verified command data and leave unassigned bytes to the gap walker."""
    value = node._value
    w = window(node)

    def read_bytes(offset, size):
        data = w.read(w.start + offset, size)
        if len(data) != size:
            raise node.ctx().not_enough(size, len(data), "RKNN command section")
        return data

    covered = set()
    task_groups, command_offsets = {}, {}
    remaining = 50000
    legacy_references = value.get("legacy_command_references", {})
    for index, graph in enumerate(graphs):
        fields = graph.value
        tensors = [tensor.value for tensor in vector(fields, "tensors")]
        nodes = vector(fields, "nodes")
        if version == 1:
            references = (legacy_references.get(str(op.tell() - w.start), []) for op in nodes)
            tasks = v1_tasks(read_bytes, tensors, sections, references)
            covered.update(task["section"] for task in tasks)
        else:
            pair = v6_task_sections(tensors, sections)
            if pair is None or used.intersection(pair):
                continue
            descriptors, commands = (sections[i] for i in pair)
            count = descriptors["length"] // TASK_WORDS.size
            if not 0 < count <= remaining:
                continue
            remaining -= count
            tasks = v6_tasks(read_bytes, descriptors, commands, len(nodes))
            if tasks:
                covered.update(pair)
                spans.append([descriptors["offset"], descriptors["offset"] + descriptors["length"]])
        if tasks:
            for task in tasks:
                spans.append([task["offset"], task["offset"] + task["length"]])
            task_groups[str(index)] = tasks
            if version == 6:
                command_offsets[str(index)] = commands["offset"]
    if task_groups:
        value["compiled_tasks"] = task_groups
    if command_offsets:
        value["command_offsets"] = command_offsets
    return covered


class Model(RknnState):
    def parse_data(self, node):
        value = node._value
        fields = value["model"].value["root_table"].value
        version = fields.get("version")
        metadata = {"version": version, "model_version": fields.get("model_version")}
        for key in ("format", "generator", "compiler", "target", "source", "input_json", "output_json", "shape_mode"):
            if key in fields:
                metadata[key] = fields[key]
        value["metadata"]["inner"] = metadata
        check = value["check"]
        spans = check["spans"].copy()
        base = window(node).start
        key = {1: "legacy_sections", 6: "sections"}.get(version)
        sections = vector(fields, key)
        used = set()
        graphs = vector(fields, "graphs")
        for graph in graphs:
            for tensor in vector(graph.value, "tensors"):
                index = tensor.value.get("section", 0)
                if key and index and index >= len(sections):
                    raise Bad("RKNN section index out of range")
                if tensor.value.get("kind") in (4, 5):
                    used.add(index)
        records = value["sections"] = []
        for section in sections:
            data = section.value.get("data")
            if data is None:
                records.append(None)
                continue
            start = data.tell() - base + 4
            size = check["lengths"][str(start - 4)]
            records.append({"offset": start, "length": size})
        covered = map_compiled_tasks(node, version, graphs, records, used, spans) if records else set()
        for i, record in enumerate(records):
            if i not in covered and record and record["length"]:
                start, size = record["offset"], record["length"]
                spans.append([start, start + size])
                if not i or i not in used:
                    region(value, f"section {i}", start, size, "non-weight section")
        if version == 6 and metadata.get("shape_mode") == "dynamic_shape":
            metadata["dynamic_shapes"] = [
                [list(vector(shape.value, "dims")) for shape in vector(input_range.value, "range")]
                for input_range in vector(fields, "dynamic_shapes")
            ]
            value["shared_sections"] = shared_sections(fields, records)
        if "rv" in value:
            spans.extend(value["rv"].pop("known"))
            spans.extend(rv_flat_weights(node, fields))
        gaps(value, spans, "compiled payload gap" if "rv" in value else "FlatBuffers gap")
        value.pop("check")
        node.ctx()._next_state(JsonBlock if value["header_size"] else Finish)
        return pparse.AGAIN


class JsonBlock(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        name = "custom" if "graph" in value else "graph"
        n = ctx.peek_int("u64")
        if not 0 < n <= MAX_JSON:
            raise Bad("RKNN JSON block exceeds supported bounds")
        start = ctx.tell() - window(node).start + 8
        # Limit nesting and the number of child nodes before queuing the
        # generic sequential JSON reader. Ignore quoted punctuation.
        raw = extent(node, start, n).peek(n)
        depth = containers = separators = 0
        quoted = False
        for token in re.finditer(rb'\\.|[",{}\[\]]', raw):
            c = token[0]
            if c == b'"':
                quoted = not quoted
            elif not quoted and c == b",":
                separators += 1
                if separators > 250000:
                    raise Bad("RKNN JSON item budget exceeded")
            elif not quoted and c in (b"{", b"["):
                depth += 1
                containers += 1
                if depth > 64 or containers > 50000:
                    raise Bad("RKNN JSON metadata budget exceeded")
            elif not quoted and c in (b"}", b"]"):
                depth -= 1
                if depth < 0:
                    raise Bad("Invalid RKNN JSON nesting")
        if depth or quoted:
            raise Bad("Unclosed RKNN JSON structure")
        source = child(node, name + ".json", start, n)
        root = json_parser()(source, "rknn_" + name).new_result_root(parent=node)
        value[name] = root
        value[name + "_size"] = n
        ctx.skip(8 + n)
        ctx.queue(root, required=True)
        ctx._next_state(Custom if name == "custom" else Graph)
        return pparse.AGAIN


def plain(obj, depth=0):
    if depth > 64:
        raise Bad("Excessive RKNN JSON nesting")
    while isinstance(obj, pparse.Node):
        obj = obj.value
    if isinstance(obj, dict):
        return {k: plain(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [plain(v, depth + 1) for v in obj]
    return obj


def bounds(record, offset, length, limit):
    start, n = record.get(offset), record.get(length)
    if type(start) is not int or type(n) is not int or min(start, n) < 0 or start + n > limit:
        raise Bad("RKNN subrange outside block")
    return start, n


class Graph(RknnState):
    def parse_data(self, node):
        value = node._value
        graph = plain(value["graph"])
        if not isinstance(graph, dict):
            raise Bad("Expected RKNN JSON object")
        value["metadata"]["json"] = {
            k: graph[k]
            for k in (
                "version",
                "target_platform",
                "ori_network_platform",
                "network_platform",
                "ovxlib_version",
                "name",
                "optimization_level",
            )
            if k in graph
        }
        version = value["metadata"]["version"]
        if version == 1:
            constants = graph.get("const_tensor", [])
            if not isinstance(constants, list) or len(constants) > 50000:
                raise Bad("Invalid RKNN constant table")
            value["pending_constants"] = constants
            node.ctx()._next_state(LegacyConstant)
        else:
            node.ctx()._next_state(JsonBlock if version == 2 and value["header_size"] == 24 else Finish)
        return pparse.AGAIN


class LegacyConstant(RknnState):
    def parse_data(self, node):
        value = node._value
        index = len(value["constants"])
        if index == len(value["pending_constants"]):
            value.pop("pending_constants")
            gaps(value, [(c["offset"], c["offset"] + c["length"]) for c in value["constants"]], "legacy gap")
            node.ctx()._next_state(Finish)
        else:
            item = value["pending_constants"][index]
            if not isinstance(item, dict):
                raise Bad("Invalid RKNN constant")
            start, n = bounds(item, "offset", "len", value["payload_size"])
            start += value["header_size"]
            data = node.ctx().parser().new_node(node, state=Data, reader=extent(node, start, n))
            value["constants"].append({"offset": start, "length": n, "data": data})
        return pparse.AGAIN


class Custom(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        items = plain(value["custom"])
        n = ctx.peek_int("u64")
        start = ctx.tell() - window(node).start + 8
        extent(node, start, n)
        parts = []
        if isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict):
            for key in ("vx_kernel_bin", "op_lib_x86", "op_lib_aarch64"):
                off, size = bounds(items[0], key + "_offset", key + "_len", n)
                if off != sum(x[2] for x in parts):
                    raise Bad("Noncontiguous RKNN custom block")
                parts.append((key, start + off, size))
        if sum(x[2] for x in parts) != n:
            region(value, "custom payload", start, n, "unrecognized directory")
        else:
            for key, pos, size in parts:
                if (
                    key.startswith("op_lib")
                    and size >= 4
                    and window(node).read(window(node).start + pos, 4) == b"\x7fELF"
                ):
                    child(node, key + ".so", pos, size)
                    region(value, key, pos, size, "ELF library", "embedded")
                else:
                    region(value, key, pos, size, "custom binary")
        ctx.skip(n + 8)
        ctx._next_state(Finish)
        return pparse.AGAIN


class Finish(RknnState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        w = window(node)
        size = w.remaining(w.start)
        if size is None:
            raise pparse.EndOfDataException("RKNN end pending")
        offset = ctx.tell() - w.start
        encrypted = value["metadata"].get("encrypted")
        region(
            value,
            "ciphertext" if encrypted else "remainder",
            offset,
            size - offset,
            "CYPTRKNN" if encrypted else "unrecognized bytes",
            "encrypted" if encrypted else "opaque",
        )
        value["size"] = size
        ctx._next_state(Complete)
        return pparse.ASCEND
