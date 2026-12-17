"""Offset-indexed NNabla C Runtime v2/v3 records."""

from __future__ import annotations

import struct
from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window

from .meta import NNB_HEADER_SIZE, NNB_TYPES, nnb_header, region
from .state import NnablaComplete, NnablaParsingState


class NnbHeader(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        raw = ctx.peek_exact(NNB_HEADER_SIZE, "NNB header")
        order = "<" if raw[0] in (2, 3) else ">"
        header = nnb_header(raw, order)
        if header is None:
            raise pparse.UnsupportedFormatException("invalid NNB version, counts, or list indices")
        version, api, count, length, lists = header
        start = NNB_HEADER_SIZE + count * 4
        node._value.update(
            format="nnb",
            metadata={"version": version, "api_level": api, "byte_order": order},
            lists=lists,
            memory_index=[],
            data_offset=start,
            data_size=length,
            variables=[],
            functions=[],
            buffers=[],
            inputs=[],
            outputs=[],
            regions=[],
            spans=[[0, start]],
            index_count=count,
        )
        ctx.skip(NNB_HEADER_SIZE)
        ctx._next_state(NnbIndex)
        return pparse.AGAIN


class NnbIndex(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        root = node._value
        offsets = root["memory_index"]
        if len(offsets) == root["index_count"]:
            distinct = list(dict.fromkeys(offsets))
            root["allocation_ends"] = dict(zip(map(str, distinct), distinct[1:] + [root["data_size"]]))
            ctx._next_state(NnbLists)
            return pparse.AGAIN
        (offset,) = ctx.peek_unpack(root["metadata"]["byte_order"] + "I", "NNB memory index")
        if offset > root["data_size"] or offset % 4 or (offsets and offset < offsets[-1]) or (not offsets and offset):
            raise pparse.UnsupportedFormatException("invalid NNB memory offset")
        ctx.skip(4)
        offsets.append(offset)
        return pparse.AGAIN


def allocation(root, index, length, name):
    offsets = root["memory_index"]
    if not 0 <= index < len(offsets):
        raise pparse.UnsupportedFormatException(f"NNB {name} index outside memory table")
    relative = offsets[index]
    available = root["allocation_ends"][str(relative)] - relative
    if not 0 <= length <= available:
        raise pparse.UnsupportedFormatException(f"NNB {name} extends beyond its allocation")
    return root["data_offset"] + relative, available


def read_at(node, offset, length, name):
    ctx = node.ctx()
    data, base, size = source_window(ctx.parser().source())
    if size is not None and offset + length > size:
        raise ctx.not_enough(length, max(0, size - offset), name)
    pparse.memory.admit(length, name)
    raw = data.open(base + offset).peek(length)
    if len(raw) != length:
        raise ctx.not_enough(length, len(raw), name)
    return raw


def array_at(node, count, index, name):
    root = node._value
    offset, _ = allocation(root, index, count * 4, name)
    if not count:
        return [], [offset, offset]
    raw = read_at(node, offset, count * 4, name)
    order = root["metadata"]["byte_order"]
    return [value for (value,) in struct.iter_unpack(order + "I", raw)], [offset, offset + len(raw)]


def check_refs(refs, count, name):
    if any(ref >= count for ref in refs):
        raise pparse.UnsupportedFormatException(f"NNB {name} contains an out-of-range variable reference")


class NnbLists(NnablaParsingState):
    def parse_data(self, node):
        root = node._value
        tables = {}
        spans = []
        for name, (count, index) in root["lists"].items():
            tables[name], span = array_at(node, count, index, name)
            spans.append(span)
        for name in ("inputs", "outputs"):
            check_refs(tables[name], len(tables["variables"]), name)
        root.update(
            buffers=tables["buffers"],
            inputs=tables["inputs"],
            outputs=tables["outputs"],
            variable_indices=tables["variables"],
            function_indices=tables["functions"],
        )
        root["spans"].extend(spans)
        node.ctx()._next_state(NnbVariable)
        return pparse.AGAIN


class NnbVariable(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        root = node._value
        index = len(root["variables"])
        if index == len(root["variable_indices"]):
            ctx._next_state(NnbFunction)
            return pparse.AGAIN
        offset, _ = allocation(root, root["variable_indices"][index], 20, "variable")
        raw = read_at(node, offset, 20, "NNB variable")
        order = root["metadata"]["byte_order"]
        native_id, count, dims_index, dtype, data_index = struct.unpack(order + "IiIB3xi", raw)
        if native_id != index or not 0 <= count <= 64:
            raise pparse.UnsupportedFormatException("invalid NNB variable ID or rank")
        shape, shape_span = array_at(node, count, dims_index, "variable shape")
        code, fp_pos = dtype & 15, dtype >> 4
        name, width = NNB_TYPES.get(code, (f"dtype_{code}", None))
        elements = prod(shape)
        nbytes = None if width is None else (elements * width + 7) // 8
        record = {
            "index": index,
            "name": str(index),
            "shape": shape,
            "type": name,
            "dtype_id": code,
            "elem_count": elements,
            "fp_pos": fp_pos,
            "data_index": data_index,
            "nbytes": nbytes,
        }
        spans = [[offset, offset + 13], [offset + 16, offset + 20], shape_span]
        if bytes(raw[13:16]) == b"\0\0\0":
            root["regions"].append(
                region("padding", "variable alignment", offset + 13, 3, "zero fill before i32 index")
            )
            spans.append([offset + 13, offset + 16])
        if data_index < 0:
            record["buffer"] = -data_index - 1
            if record["buffer"] >= len(root["buffers"]):
                record["buffer_unassigned"] = True
        else:
            data_offset, _ = allocation(root, data_index, nbytes or 0, "constant")
            record["offset"] = data_offset
            if nbytes is not None:
                data, base, _ = source_window(ctx.parser().source())
                record["data"] = ctx.parser().new_node(
                    node, reader=data.open(base + data_offset), length=nbytes, state=NnbBytes
                )
                spans.append([data_offset, data_offset + nbytes])
        root["variables"].append(record)
        root["spans"].extend(spans)
        return pparse.AGAIN


class NnbFunction(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        root = node._value
        index = len(root["functions"])
        if index == len(root["function_indices"]):
            ctx._next_state(NnbFinish)
            return pparse.AGAIN
        offset, available = allocation(root, root["function_indices"][index], 20, "function")
        raw = read_at(node, offset, 20, "NNB function")
        op, impl, ni, ii, no, oi = struct.unpack(root["metadata"]["byte_order"] + "HHiIiI", raw)
        inputs, in_span = array_at(node, ni, ii, "function inputs")
        outputs, out_span = array_at(node, no, oi, "function outputs")
        for refs in (inputs, outputs):
            check_refs(refs, len(root["variables"]), "function")
        record = {
            "index": index,
            "type_id": op,
            "implementation": impl,
            "inputs": inputs,
            "outputs": outputs,
            "offset": offset,
        }
        if available > 20:
            record["arguments"] = region(
                "opaque",
                "function arguments",
                offset + 20,
                available - 20,
                "remaining allocation after the common function header",
            )
        root["functions"].append(record)
        root["spans"].extend([[offset, offset + 20], in_span, out_span])
        return pparse.AGAIN


class NnbBytes(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = bytes(ctx.read_exact(ctx.left(), "NNB constant bytes"))
        ctx.finish(node, advance_parent=False)
        ctx._next_state(NnablaComplete)
        return pparse.ASCEND


class NnbFinish(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        root = node._value
        declared = root["data_offset"] + root["data_size"]
        read_at(node, declared - 1, 1, "end of NNB data area")
        _, _, size = source_window(ctx.parser().source())
        spans = sorted(pair for pair in root["spans"] if pair[0] != pair[1])
        known = end = 0
        for start, stop in spans:
            if start > end:
                root["regions"].append(
                    region(
                        "opaque",
                        "unclassified NNB data",
                        end,
                        start - end,
                        "outside proven record and constant extents",
                    )
                )
            known += max(0, stop - max(start, end))
            end = max(end, stop)
        if declared > end:
            root["regions"].append(
                region(
                    "opaque", "unclassified NNB data", end, declared - end, "outside proven record and constant extents"
                )
            )
        if size is not None and size > declared:
            root["regions"].append(
                region("opaque", "trailing bytes", declared, size - declared, "past the declared data area")
            )
        root["coverage"] = {"total": size, "mapped": known}
        del root["allocation_ends"], root["spans"]
        ctx._next_state(NnablaComplete)
        return pparse.ASCEND
