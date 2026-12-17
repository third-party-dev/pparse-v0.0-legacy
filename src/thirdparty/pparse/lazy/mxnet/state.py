"""Progressive states for the dmlc-stream layouts in FORMAT-mxnet.md."""

from __future__ import annotations

import math
import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import SourceWindow

MAGIC = struct.pack("<Q", 0x112)
VERSIONS = {0xF993FAC8: 1, 0xF993FAC9: 2, 0xF993FACA: 3}
TYPES = ("F32", "F64", "F16", "U8", "I32", "I8", "I64", "BOOL", "I16", "U16", "U32", "U64", "BF16")
STORAGE = ("dense", "row_sparse", "csr")
AUX_ROLES = ((), ("indices",), ("indptr", "indices"))
MAX_OFFSET = (1 << 63) - 1
MAX_RANK = 1024
MAX_NAME = 1 << 20


class MxnetState(pparse.State):
    """Base state for MXNet."""


class MxnetComplete(MxnetState, pparse.CompleteState):
    """Terminal state."""


def _child_root(parent: pparse.Node, extraction: pparse.Extraction, module: str, key: str) -> pparse.Node:
    existing = extraction.results().get(key)
    if existing is not None:
        return existing
    factory = pparse.default_registry().parser(module)
    root = factory()(extraction, key).new_result_root(parent=parent)
    parent.ctx().queue(root)
    return root


class MxnetStart(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        parser = ctx.parser()
        head = ctx.peek_exact(4, "MXNet signature")
        if head == MAGIC[:4]:
            ctx._next_state(MxnetListHeader)
            return pparse.AGAIN
        if head[:2] == b"PK":
            node._value.update(
                format="npz", numpy=_child_root(node, parser.source(), "thirdparty.pparse.lazy.numpy", "numpy")
            )
        elif ctx.peek(4096).lstrip(b" \r\n\t\xef\xbb\xbf").startswith(b"{"):
            params = parser.members().get("params")
            node._value.update(
                format="symbol",
                symbol=_child_root(node, parser.source(), "thirdparty.pparse.lazy.json", "mxnet_symbol"),
                params=None,
            )
            if params is not None:
                node._value["params"] = _child_root(node, params, "thirdparty.pparse.lazy.mxnet", "mxnet")
            else:
                node._value["regions"] = [
                    {
                        "name": "checkpoint parameters",
                        "kind": "missing",
                        "offset": None,
                        "length": None,
                        "evidence": "no matching checkpoint companion",
                    }
                ]
        else:
            raise pparse.UnsupportedFormatException("Not an MXNet NDArray list, Symbol JSON or NumPy archive")
        ctx._next_state(MxnetComplete)
        return pparse.ASCEND


class MxnetListHeader(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        magic, reserved, count = ctx.peek_unpack("<8sQQ", "MXNet NDArray list header")
        if magic != MAGIC or reserved:
            raise pparse.UnsupportedFormatException("Invalid MXNet NDArray list header")
        length = SourceWindow(ctx.parser().source()).remaining(node.tell())
        if length is not None and 32 + count * 4 > length:
            raise ctx.not_enough(32 + count * 4, length, "MXNet NDArray list minimum extent")
        if count > MAX_OFFSET // 4:
            raise pparse.UnsupportedFormatException("MXNet array count cannot fit in a file")
        ctx.skip(24)
        node._value.update(format="params", count=count, tensors=[], names=[], regions=[])
        ctx._next_state(MxnetNextRecord)
        return pparse.AGAIN


class MxnetNextRecord(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        values = node._value
        if len(values["tensors"]) == values["count"]:
            ctx._next_state(MxnetNameCount)
        else:
            index = len(values["tensors"])
            value = {"index": index, "name": str(index)}
            child = ctx.parser().new_node(node, value=value, state=MxnetRecord, queue=True, required=True)
            values["tensors"].append(child)
        return pparse.AGAIN


def _read_shape(ctx: pparse.NodeContext, dim_fmt: str, rank: int | None = None) -> list[int] | None:
    if rank is None:
        rank = ctx.read_i32()
    if rank == -1 and dim_fmt == "q":
        return None
    if not 0 <= rank <= MAX_RANK:
        raise pparse.UnsupportedFormatException(f"Unsupported MXNet rank {rank}")
    return list(ctx.unpack(f"<{rank}{dim_fmt}", "MXNet shape"))


def _element_count(shape: list[int]) -> int:
    if any(dim < 0 for dim in shape):
        raise pparse.UnsupportedFormatException("Negative dimension in stored MXNet tensor")
    return math.prod(shape)


def _buffer(dtype: int, shape: list[int]) -> dict:
    if not 0 <= dtype < len(TYPES):
        raise pparse.UnsupportedFormatException(f"Unknown MXNet dtype {dtype}")
    name = TYPES[dtype]
    count = _element_count(shape)
    return {
        "type": name,
        "dtype_id": dtype,
        "shape": shape,
        "elem_count": count,
        "nbytes": count * pparse.Tensor.STTYPE_SIZE[name],
    }


class MxnetRecord(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        window = SourceWindow(ctx.parser().source())
        try:
            consumed, fields, payloads = self._record(ctx, window)
        except pparse.EndOfDataException:
            ctx.seek(node.tell())
            raise
        except pparse.UnsupportedFormatException as error:
            offset = node.tell() - window.start
            ctx.parent()._value["regions"] = [
                {
                    "kind": "opaque",
                    "name": "unsupported NDArray layout",
                    "offset": offset,
                    "length": window.remaining(node.tell()),
                    "evidence": str(error),
                }
            ]
            raise

        for payload in payloads:
            position = window.start + payload["offset"]
            payload["data"] = ctx.parser().new_node(
                node, reader=pparse.Range(window.data.open(position), payload["nbytes"]), state=MxnetData
            )
        node._value.update(fields)
        ctx.seek(consumed)
        ctx.finish(node)
        ctx._next_state(MxnetComplete)
        return pparse.ASCEND

    @staticmethod
    def _record(ctx: pparse.NodeContext, window: SourceWindow) -> tuple[int, dict, list[dict]]:
        magic = ctx.read_u32()
        version = VERSIONS.get(magic, 0)
        storage_id = ctx.read_i32() if version >= 2 else 0
        if storage_id not in range(len(STORAGE)) or (version == 3 and storage_id != 0):
            raise pparse.UnsupportedFormatException(f"Unsupported MXNet storage type {storage_id}")
        storage_shape = _read_shape(ctx, "q") if storage_id else None
        shape = _read_shape(ctx, "q") if version else _read_shape(ctx, "I", magic)
        fields = {"version": version, "storage": STORAGE[storage_id], "shape": shape, "aux": []}
        if shape is None or (version < 3 and not shape) or (version == 3 and -1 in shape):
            fields.update(kind="none", type=None, nbytes=0, elem_count=0)
            return ctx.tell(), fields, []

        device, device_id, dtype = ctx.unpack("<iii", "MXNet NDArray context and dtype")
        if storage_id and storage_shape is None:
            raise pparse.UnsupportedFormatException("MXNet sparse array has no storage shape")
        payload = _buffer(dtype, shape if storage_shape is None else storage_shape)
        aux = []
        for role in AUX_ROLES[storage_id]:
            aux_type = ctx.read_i32()
            aux_shape = _read_shape(ctx, "q")
            if aux_shape is None:
                raise pparse.UnsupportedFormatException("MXNet sparse index has no shape")
            item = _buffer(aux_type, aux_shape)
            item["name"] = role
            aux.append(item)

        position = ctx.tell()
        for item in [payload, *aux]:
            item["offset"] = position - window.start
            position += item["nbytes"]
            if position - window.start > MAX_OFFSET:
                raise pparse.UnsupportedFormatException("MXNet tensor extent exceeds the stream offset limit")
        if position > ctx.tell() and not window.read(position - 1, 1):
            raise ctx.not_enough(position - ctx.tell(), ctx.left(), "MXNet tensor storage")

        # The tensor metadata retains logical shape; the data node covers the stored values only.
        payload["stored_shape"] = payload["shape"]
        payload["shape"] = shape
        payload["elem_count"] = _element_count(shape)
        fields.update(kind="tensor", device=device, device_id=device_id, aux=aux)
        fields.update(payload)
        return position, fields, [fields, *aux]


class MxnetData(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "MXNet tensor data")
        ctx._next_state(MxnetComplete)
        return pparse.ASCEND


class MxnetNameCount(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        count = ctx.peek_int("u64")
        if count not in (0, node._value["count"]):
            raise pparse.UnsupportedFormatException("MXNet name count must be zero or equal the array count")
        ctx.skip(8)
        node._value["name_count"] = count
        ctx._next_state(MxnetName)
        return pparse.AGAIN


class MxnetName(MxnetState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        values = node._value
        index = len(values["names"])
        if index == values["name_count"]:
            window = SourceWindow(ctx.parser().source())
            tail = window.remaining(ctx.tell())
            if tail:
                values["regions"].append(
                    {
                        "kind": "opaque",
                        "name": "trailer",
                        "offset": ctx.tell() - window.start,
                        "length": tail,
                        "evidence": "bytes follow the name table",
                    }
                )
            ctx._next_state(MxnetComplete)
            return pparse.ASCEND
        length = ctx.peek_int("u64")
        if length > MAX_NAME:
            raise pparse.UnsupportedFormatException("MXNet tensor name exceeds the parser limit")
        raw = ctx.peek_exact(8 + length, "MXNet tensor name")[8:]
        try:
            name = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise pparse.UnsupportedFormatException("MXNet tensor name is not valid UTF-8") from error
        ctx.skip(8 + length)
        values["names"].append(name)
        values["tensors"][index].value["name"] = name
        return pparse.AGAIN
