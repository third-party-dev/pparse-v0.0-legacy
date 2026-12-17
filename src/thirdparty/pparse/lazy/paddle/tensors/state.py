#!/usr/bin/env python3

# paddle/tensors/state.py

"""
Paddle DenseTensor stream states (docs/formats/FORMAT-paddle.md, P2). One record is one child node:

    PdTensorsNext (root)    at the end of the range: Complete; otherwise a record child (queued, required)
    PdTensorHeader          u32 version (= 0), u64 lod_level (<= MAX_LOD_LEVEL)
    PdTensorLod             one LoD level per step: u64 byte_size, then the offsets
    PdTensorDesc            u32 tensor_version (= 0), i32 desc_size, the TensorDesc protobuf (a queued child)
    PdTensorData            dtype, dims -> nbytes; the payload node; the record ends
    PdTensorPayload         the raw data, read on demand (never queued)

Offsets stored in values are relative to the extraction start (``source_window``); payload nodes use absolute
reader offsets. Nothing here loads a node. A step either completes or raises ``EndOfDataException`` before
consuming anything, so every state can be resumed.
"""

from __future__ import annotations

import struct
from typing import Any, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.paddle import meta
from thirdparty.pparse.lazy.protobuf.state import require_payload
from thirdparty.pparse.lib.derive import source_window


class PdTensorsParsingState(pparse.State):
    """Base class of Paddle tensor stream parser states."""


class PdTensorsComplete(PdTensorsParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _bad(message: str) -> pparse.UnsupportedFormatException:
    return pparse.UnsupportedFormatException(message)


def _window(ctx: pparse.NodeContext) -> Any:
    """``(data, base, size)``: ``size`` is the extraction size once final, else ``None``."""
    return source_window(ctx.parser().source())


def flat(values: Any) -> List[Any]:
    """A repeated protobuf scalar as one flat list (unpacked items and packed runs, one node per run)."""
    out: List[Any] = []
    for item in values or []:
        item = item.value if isinstance(item, pparse.Node) else item
        if isinstance(item, (list, tuple)):
            out.extend(item)
        else:
            out.append(item)
    return out


class PdTensorPayload(PdTensorsParsingState):
    """The raw bytes of one tensor: read when the node is loaded."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        node._value = ctx.read_exact(ctx.left(), "paddle tensor data")
        ctx._next_state(PdTensorsComplete)
        return pparse.ASCEND


class PdTensorsNext(PdTensorsParsingState):
    """Root: one record per step. A stream that ends between two records is complete."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        _data, base, _size = _window(ctx)
        records = node._value.setdefault("records", [])
        if ctx.left() == 0:
            node._value["end_offset"] = ctx.tell() - base
            ctx._next_state(PdTensorsComplete)
            return pparse.ASCEND
        record = ctx.parser().new_node(
            node,
            value={"index": len(records), "offset": ctx.tell() - base},
            state=PdTensorHeader,
            queue=True,
            required=True,
        )
        records.append(record)
        return pparse.AGAIN


class PdTensorHeader(PdTensorsParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        version, lod_level = ctx.peek_unpack("<IQ", "paddle tensor header")
        if version != 0:
            raise _bad(f"unsupported Paddle tensor version {version}")
        if lod_level > meta.MAX_LOD_LEVEL:
            raise _bad(f"implausible Paddle LoD level count {lod_level}")
        ctx.skip(12)
        node._value.update(version=version, lod_level=lod_level, lod=[])
        ctx._next_state(PdTensorLod if lod_level else PdTensorDesc)
        return pparse.AGAIN


class PdTensorLod(PdTensorsParsingState):
    """One LoD level: ``u64 byte_size`` and ``byte_size`` bytes of ``size_t`` offsets (source only: no sample)."""

    MAX_LEVEL_BYTES = 1 << 24

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        (byte_size,) = ctx.peek_unpack("<Q", "paddle LoD level size")
        if byte_size > self.MAX_LEVEL_BYTES:  # a level that is merely cut short asks for more data below
            raise _bad(f"implausible Paddle LoD level size {byte_size}")
        raw = ctx.peek_exact(8 + byte_size, "paddle LoD level")[8:]
        ctx.skip(8 + byte_size)
        offsets: Optional[List[int]] = list(struct.unpack(f"<{byte_size // 8}Q", raw)) if byte_size % 8 == 0 else None
        lod = node._value["lod"]
        lod.append({"byte_size": byte_size, "offsets": offsets})
        if len(lod) >= node._value["lod_level"]:
            ctx._next_state(PdTensorDesc)
        return pparse.AGAIN


class PdTensorDesc(PdTensorsParsingState):
    """``tensor_version``, ``desc_size`` and the ``TensorDesc`` protobuf, which is parsed by a queued child."""

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        tensor_version, desc_size = ctx.peek_unpack("<Ii", "paddle tensor descriptor header")
        if tensor_version != 0:
            raise _bad(f"unsupported Paddle tensor_version {tensor_version}")
        if not 0 < desc_size <= meta.MAX_DESC_SIZE:
            raise _bad(f"implausible Paddle TensorDesc size {desc_size}")
        ctx.peek_exact(8 + desc_size, "paddle TensorDesc")
        _data, base, _size = _window(ctx)
        ctx.skip(8)

        from thirdparty.pparse.lazy.protobuf import PADDLE_TENSOR_DESC_OPTIONS, configure_pparser

        desc_range = pparse.Range(ctx.dup(), desc_size)
        pb_parser = configure_pparser(**PADDLE_TENSOR_DESC_OPTIONS).from_reader(desc_range, parent=node, name="tensor_desc.pb")
        root = pb_parser.new_result_root(parent=node)
        node._value.update(tensor_version=tensor_version, desc_offset=ctx.tell() - base, desc_size=desc_size, desc=root)
        ctx.skip(desc_size)
        ctx.queue(root, required=True)  # the next state reads it
        ctx._next_state(PdTensorData)
        return pparse.AGAIN


class PdTensorData(PdTensorsParsingState):
    """dtype and dims give the data length; the record ends after it."""

    MAX_NBYTES = 1 << 48

    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        value = node._value
        desc = value["desc"].value
        code = desc.get("data_type")
        info = meta.dtype_info(code) if isinstance(code, int) else None
        dims = flat(desc.get("dims"))
        value.update(dtype=info[0] if info else None, dtype_code=code, dims=dims, elem_count=None, nbytes=None)
        if info is None:
            raise _bad(f"Paddle tensor dtype {code!r} has no known element size")
        count = meta.element_count(dims)
        if count is None:
            raise _bad(f"Paddle tensor dims {dims[:8]!r} are dynamic or too long")
        nbytes = count * info[1]
        if nbytes > self.MAX_NBYTES:
            raise _bad(f"implausible Paddle tensor size {nbytes}")
        value.update(elem_count=count, nbytes=nbytes)

        data, base, size = _window(ctx)
        start = ctx.tell()
        if size is not None:
            if start - base + nbytes > size:
                raise ctx.not_enough(nbytes, max(0, size - (start - base)), "paddle tensor data")
        else:
            require_payload(ctx, nbytes)
        value["data_offset"] = start - base
        value["data"] = ctx.parser().new_node(node, reader=data.open(start), length=nbytes, state=PdTensorPayload)
        ctx.skip(nbytes)
        value["end"] = ctx.tell() - base
        ctx.finish(node)
        ctx._next_state(PdTensorsComplete)
        return pparse.ASCEND
