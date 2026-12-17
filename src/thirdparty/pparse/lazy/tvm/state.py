"""Bounded TVM dmlc streams. Layout evidence lives in FORMAT-tvm.md."""

from __future__ import annotations

import math
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

PARAMS = bytes.fromhex("b79c04054f8de5f7")
NDARRAY = bytes.fromhex("3fa1b496f0405edd")
VM = {0xD225DE2F4214151D: 1, 0xD225DE2F4214151E: 2}
MAX_STRING = 1 << 20
MAX_OFFSET = (1 << 63) - 1
DTYPES = {0: "I", 1: "U", 2: "F", 4: "BF", 5: "C"}
CONST_SCALARS = {1: "<q", 3: "<d", 5: "<BBH"}


class TvmState(pparse.State):
    """Base state for TVM artifacts."""


class TvmComplete(TvmState, pparse.CompleteState):
    """Terminal state."""


def string(ctx, *, limit=MAX_STRING):
    length = ctx.peek_int("u64")
    if length > limit:
        raise pparse.UnsupportedFormatException("TVM string exceeds the supported length")
    data = ctx.peek_exact(8 + length, "TVM string")[8:]
    try:
        value = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise pparse.UnsupportedFormatException("Invalid TVM string encoding") from error
    ctx.skip(8 + length)
    return value


def count(ctx, minimum):
    n = ctx.peek_int("u64")
    if n > MAX_OFFSET // minimum:
        raise pparse.UnsupportedFormatException("TVM count cannot fit in a file")
    remaining = SourceWindow(ctx.parser().source()).remaining(ctx.tell())
    if remaining is not None and 8 + minimum * n > remaining:
        raise ctx.not_enough(8 + minimum * n, remaining, "TVM record vector")
    ctx.skip(8)
    return n


def span(node, length):
    ctx = node.ctx()
    window = SourceWindow(ctx.parser().source())
    start = ctx.tell()
    if not 0 <= length <= MAX_OFFSET - (start - window.start):
        raise pparse.UnsupportedFormatException("TVM data extent exceeds the stream offset limit")
    if length and not window.read(start + length - 1, 1):
        raise ctx.not_enough(length, 0, "TVM payload")
    reader = pparse.Range(window.data.open(start), length)
    ctx.skip(length)
    return start - window.start, reader


def opaque(node, name, evidence):
    ctx = node.ctx()
    window = SourceWindow(ctx.parser().source())
    offset = ctx.tell()
    node._value.setdefault("regions", []).append(
        {
            "kind": "opaque",
            "name": name,
            "offset": offset - window.start,
            "length": window.remaining(offset),
            "evidence": evidence,
        }
    )
    ctx._next_state(TvmComplete)
    return pparse.ASCEND


def record(node, state, value):
    return node.ctx().parser().new_node(node, value=value, state=state, queue=True, required=True)


def carrier(parent, source, module, key):
    root = source.results().get(key)
    if root is None:
        factory = pparse.default_registry().parser(module)
        root = factory()(source, key).new_result_root(parent=parent)
        parent.ctx().queue(root)
    return root


class TvmStart(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        if parser.blob:
            ctx._next_state(BlobHeader)
            return pparse.AGAIN
        head = ctx.peek_exact(4, "TVM header")
        if head == PARAMS[:4]:
            ctx._next_state(ParamsHeader)
            return pparse.AGAIN
        if int.from_bytes(head, "little") in {magic & 0xFFFFFFFF for magic in VM}:
            ctx._next_state(VmHeader)
            return pparse.AGAIN
        if head == b"\x7fELF":
            node._value.update(format="elf", elf=carrier(node, source, "thirdparty.pparse.lazy.elf", "elf"))
        elif ctx.peek(4096).lstrip(b" \r\n\t\xef\xbb\xbf").startswith(b"{"):
            graph = carrier(node, source, "thirdparty.pparse.lazy.json", "tvm_json")
            params = parser.members().get("params")
            member = carrier(node, params, "thirdparty.pparse.lazy.tvm", "tvm") if params is not None else None
            node._value.update(format="json", json=graph, params=member)
        else:
            raise pparse.UnsupportedFormatException("Invalid TVM artifact signature")
        ctx._next_state(TvmComplete)
        return pparse.ASCEND


class TvmData(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "TVM deferred data")
        ctx._next_state(TvmComplete)
        return pparse.ASCEND


class ParamsHeader(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic, reserved = ctx.peek_unpack("<8sQ", "TVM parameter header")
        if magic != PARAMS or reserved != 0:
            raise pparse.UnsupportedFormatException("Invalid TVM parameter header")
        ctx.skip(16)
        node._value.update(format="params", names=[], tensors=[], regions=[])
        ctx._next_state(ParamsNameCount)
        return pparse.AGAIN


class ParamsNameCount(TvmState):
    def parse_data(self, node):
        node._value["name_count"] = count(node.ctx(), 8)
        node.ctx()._next_state(ParamsName)
        return pparse.AGAIN


class ParamsName(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if len(value["names"]) < value["name_count"]:
            value["names"].append(string(ctx))
        else:
            n = ctx.peek_int("u64")
            if n != value["name_count"]:
                raise pparse.UnsupportedFormatException("TVM name and tensor counts disagree")
            count(ctx, 40)
            ctx._next_state(ParamsTensor)
        return pparse.AGAIN


class ParamsTensor(TvmState):
    def parse_data(self, node):
        value = node._value
        tensors = value["tensors"]
        index = len(tensors)
        if index < len(value["names"]):
            tensors.append(record(node, TensorRecord, {"name": value["names"][index], "index": index}))
            return pparse.AGAIN
        return finish_stream(node)


def finish_stream(node):
    ctx = node.ctx()
    if SourceWindow(ctx.parser().source()).remaining(ctx.tell()):
        return opaque(node, "trailer", "bytes after the final TVM record")
    ctx._next_state(TvmComplete)
    return pparse.ASCEND


def tensor_fields(node):
    ctx = node.ctx()
    magic, reserved, dev, dev_id, rank, code, bits, lanes = ctx.peek_unpack("<8sQiiiBBH", "TVM NDArray header")
    if magic != NDARRAY or reserved != 0 or dev != 1 or not 0 <= rank <= 1024 or bits == 0 or lanes == 0:
        raise pparse.UnsupportedFormatException("Invalid TVM NDArray header")
    header = ctx.peek_exact(40 + 8 * rank, "TVM NDArray shape and byte length")
    *shape, length = struct.unpack_from(f"<{rank}qq", header, 32)
    if any(dim < 0 for dim in shape) or length < 0:
        raise pparse.UnsupportedFormatException("Invalid TVM NDArray dimensions or size")
    ctx.skip(len(header))
    offset, reader = span(node, length)
    elements = math.prod(shape)
    expected = elements * ((bits + 7) // 8) if lanes == 1 else None
    dtype = ("BOOL" if code == 6 else f"{DTYPES[code]}{bits}" if code in DTYPES else None) if lanes == 1 else None
    return {
        "type": dtype,
        "shape": shape,
        "elem_count": elements,
        "offset": offset,
        "nbytes": length,
        "expected_nbytes": expected,
        "size_matches": None if expected is None else length == expected,
        "dtype_code": code,
        "dtype_bits": bits,
        "dtype_lanes": lanes,
        "device_type": dev,
        "device_id": dev_id,
        "data": ctx.parser().new_node(node, reader=reader, state=TvmData),
    }


class TensorRecord(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        try:
            values = tensor_fields(node)
        except pparse.EndOfDataException:
            ctx.seek(node.tell())
            raise
        node._value.update(values)
        ctx.finish(node)
        ctx._next_state(TvmComplete)
        return pparse.ASCEND


class VmHeader(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        magic = ctx.peek_int("u64")
        if magic not in VM:
            raise pparse.UnsupportedFormatException("Invalid TVM VM signature")
        ctx.skip(8)
        try:
            version = string(ctx)
        except pparse.EndOfDataException:
            ctx.seek(node.tell())
            raise
        node._value.update(
            format="vm", version=version, layout=VM[magic], functions=[], memory_scopes=[], constants=[], regions=[]
        )
        if version != "0.14":
            return opaque(node, "VM body", f"unsupported version {version}")
        ctx._next_state(VmFunctionsCount)
        return pparse.AGAIN


class VmFunctionsCount(TvmState):
    def parse_data(self, node):
        node._value["function_count"] = count(node.ctx(), 52)
        node.ctx()._next_state(VmFunctions)
        return pparse.AGAIN


class VmFunctions(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if len(value["functions"]) < value["function_count"]:
            value["functions"].append(record(node, VmFunction, {}))
        else:
            ctx._next_state(VmScopesCount if value["layout"] == 2 else VmConstantsCount)
        return pparse.AGAIN


class VmFunction(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if "param_count" not in value:
            try:
                kind = ctx.read_i32()
                name = string(ctx)
                start, end, num_args, registers = ctx.unpack("<4q", "TVM VM function fields")
                n = count(ctx, 8)
            except pparse.EndOfDataException:
                ctx.seek(node.tell())
                raise
            value.update(
                kind=kind,
                name=name,
                start=start,
                end=end,
                num_args=num_args,
                registers=registers,
                param_count=n,
                param_names=[],
            )
        if len(value["param_names"]) < value["param_count"]:
            value["param_names"].append(string(ctx))
            return pparse.AGAIN
        ctx.finish(node)
        ctx._next_state(TvmComplete)
        return pparse.ASCEND


class VmScopesCount(TvmState):
    def parse_data(self, node):
        node._value["scope_count"] = count(node.ctx(), 16)
        node.ctx()._next_state(VmScope)
        return pparse.AGAIN


class VmScope(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if len(value["memory_scopes"]) == value["scope_count"]:
            ctx._next_state(VmConstantsCount)
        else:
            start = ctx.tell()
            try:
                index = ctx.read_i64()
                scope = string(ctx)
            except pparse.EndOfDataException:
                ctx.seek(start)
                raise
            value["memory_scopes"].append({"constant": index, "scope": scope})
        return pparse.AGAIN


class VmConstantsCount(TvmState):
    def parse_data(self, node):
        node._value["constant_count"] = count(node.ctx(), 4)
        node.ctx()._next_state(VmConstant)
        return pparse.AGAIN


class VmConstant(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        constants = node._value["constants"]
        if len(constants) == node._value["constant_count"]:
            ctx._next_state(VmOffsets)
            return pparse.AGAIN
        start = ctx.tell()
        tag = ctx.read_i32()
        try:
            if tag == 70:
                child = record(node, TensorRecord, {"name": f"constant[{len(constants)}]", "index": len(constants)})
                value = {"tag": tag, "tensor": child}
            elif tag in CONST_SCALARS:
                raw = ctx.unpack(CONST_SCALARS[tag], "TVM VM constant")
                value = {"tag": tag, "value": raw[0] if len(raw) == 1 else list(raw)}
            elif tag == 65:
                value = {"tag": tag, "value": string(ctx)}
            elif tag == 69:
                n = count(ctx, 8)
                if n > 1024:
                    raise pparse.UnsupportedFormatException("TVM VM shape constant rank exceeds supported limit")
                value = {"tag": tag, "value": list(ctx.unpack(f"<{n}q", "TVM VM shape"))}
            else:
                ctx.seek(start)
                return opaque(node, "VM constants and code", f"unknown constant tag {tag}")
        except pparse.EndOfDataException:
            ctx.seek(start)
            raise
        constants.append(value)
        return pparse.AGAIN


def word_vector(node):
    ctx = node.ctx()
    start = ctx.tell()
    try:
        n = count(ctx, 8)
        offset, reader = span(node, n * 8)
    except pparse.EndOfDataException:
        ctx.seek(start)
        raise
    return {"offset": offset, "count": n, "data": ctx.parser().new_node(node, reader=reader, state=TvmData)}


class VmOffsets(TvmState):
    def parse_data(self, node):
        node._value["instruction_offsets"] = word_vector(node)
        node.ctx()._next_state(VmWords)
        return pparse.AGAIN


class VmWords(TvmState):
    def parse_data(self, node):
        node._value["instruction_words"] = word_vector(node)
        return finish_stream(node)


class BlobHeader(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        length, n = ctx.peek_unpack("<QQ", "TVM ELF module blob header")
        window = SourceWindow(ctx.parser().source())
        total = window.remaining(ctx.tell())
        if length < 8 or n > (length - 8) // 8 or (total is not None and length != total - 8):
            raise pparse.UnsupportedFormatException("Invalid TVM ELF module blob bounds")
        if not window.read(ctx.tell() + 7 + length, 1):
            raise ctx.not_enough(length, 0, "TVM ELF module blob")
        ctx.skip(16)
        node._value.update(format="blob", count=n, modules=[], regions=[])
        ctx._next_state(BlobModule)
        return pparse.AGAIN


class BlobModule(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        modules = node._value["modules"]
        if len(modules) == node._value["count"]:
            return finish_stream(node)
        start = ctx.tell()
        tkey = string(ctx)
        if tkey == "GraphExecutorFactory":
            modules.append(record(node, BlobFactory, {"key": tkey, "names": [], "tensors": []}))
        elif tkey == "_lib":
            modules.append({"key": tkey})
        elif tkey == "_import_tree":
            try:
                rows = word_vector(node)
                children = word_vector(node)
            except pparse.EndOfDataException:
                ctx.seek(start)
                raise
            modules.append({"key": tkey, "row_ptr": rows, "children": children})
        else:
            return opaque(node, "remaining module payloads", f"unknown module type key {tkey}")
        return pparse.AGAIN


class BlobFactory(TvmState):
    def parse_data(self, node):
        ctx = node.ctx()
        value = node._value
        if "count" not in value:
            start = ctx.tell()
            try:
                length = ctx.peek_int("u64")
                ctx.skip(8)
                offset, reader = span(node, length)
                n = count(ctx, 8)
                name_count = ctx.peek_int("u64")
                if n != name_count:
                    raise pparse.UnsupportedFormatException("TVM factory name and parameter counts disagree")
                count(ctx, 8)
            except pparse.EndOfDataException:
                ctx.seek(start)
                raise
            source = ctx.parser().source()
            graph = pparse.BytesExtraction.child_of(source, f"{source.name()}/graph.json", reader)
            graph_root = carrier(node, graph, "thirdparty.pparse.lazy.json", "tvm_json")
            value.update(graph=graph_root, offset=offset, length=length, count=n)

        if len(value["names"]) < value["count"]:
            value["names"].append(string(ctx))
        elif len(value["tensors"]) < value["count"]:
            i = len(value["tensors"])
            value["tensors"].append(record(node, TensorRecord, {"name": value["names"][i], "index": i}))
        else:
            value["name"] = string(ctx)
            ctx.finish(node)
            ctx._next_state(TvmComplete)
            return pparse.ASCEND
        return pparse.AGAIN
